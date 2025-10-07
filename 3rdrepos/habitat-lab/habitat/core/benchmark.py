#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and its affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
r"""Implements evaluation of ``habitat.Agent`` inside ``habitat.Env``.
``habitat.Benchmark`` creates a ``habitat.Env`` which is specified through
the ``config_env`` parameter in constructor. The evaluation is task agnostic
and is implemented through metrics defined for ``habitat.EmbodiedTask``.
"""

import os
from collections import defaultdict
from typing import Dict, Optional

from tqdm import tqdm
import numpy as np
from habitat.config.default import get_config
from habitat.core.agent import Agent
from habitat.core.env import Env
import habitat_sim


class Benchmark:
    r"""Benchmark for evaluating agents in environments."""

    def __init__(
        self,
        config_paths: Optional[str] = None,
        eval_remote: bool = False,
        action_space: Optional[str] = None,
    ) -> None:
        r"""..

        :param config_paths: file to be used for creating the environment
        :param eval_remote: boolean indicating whether evaluation should be run remotely or locally
        """
        self.action_space = action_space
        overrides = []
        if action_space is not None:
            overrides.append("habitat/task/actions=" + self.action_space)
        config_env = get_config(config_paths, overrides)
        
        self._eval_remote = eval_remote

        if self._eval_remote is True:
            self._env = None
        else:
            self._env = Env(config=config_env)

    def remote_evaluate(
        self, agent: "Agent", num_episodes: Optional[int] = None
    ):
        # The modules imported below are specific to habitat-challenge remote evaluation.
        # These modules are not part of the habitat-lab repository.
        import pickle
        import time

        import evalai_environment_habitat  # noqa: F401
        import evaluation_pb2
        import evaluation_pb2_grpc
        import grpc

        time.sleep(60)

        def pack_for_grpc(entity):
            return pickle.dumps(entity)

        def unpack_for_grpc(entity):
            return pickle.loads(entity)

        def remote_ep_over(stub):
            res_env = unpack_for_grpc(
                stub.episode_over(evaluation_pb2.Package()).SerializedEntity
            )
            return res_env["episode_over"]

        env_address_port = os.environ.get("EVALENV_ADDPORT", "localhost:8085")
        channel = grpc.insecure_channel(env_address_port)
        stub = evaluation_pb2_grpc.EnvironmentStub(channel)

        stub.set_action_space(
            evaluation_pb2.Package(
                SerializedEntity=pack_for_grpc(self.action_space)
            )
        )

        base_num_episodes = unpack_for_grpc(
            stub.num_episodes(evaluation_pb2.Package()).SerializedEntity
        )
        num_episodes = base_num_episodes["num_episodes"]

        agg_metrics: Dict = defaultdict(float)

        count_episodes = 0

        while count_episodes < num_episodes:
            agent.reset()
            res_env = unpack_for_grpc(
                stub.reset(evaluation_pb2.Package()).SerializedEntity
            )

            while not remote_ep_over(stub):
                obs = res_env["observations"]
                action = agent.act(obs)

                res_env = unpack_for_grpc(
                    stub.act_on_environment(
                        evaluation_pb2.Package(
                            SerializedEntity=pack_for_grpc(action)
                        )
                    ).SerializedEntity
                )

            metrics = unpack_for_grpc(
                stub.get_metrics(
                    evaluation_pb2.Package(
                        SerializedEntity=pack_for_grpc(action)
                    )
                ).SerializedEntity
            )

            for m, v in metrics["metrics"].items():
                agg_metrics[m] += v
            count_episodes += 1

        avg_metrics = {k: v / count_episodes for k, v in agg_metrics.items()}

        stub.evalai_update_submission(evaluation_pb2.Package())

        return avg_metrics

    def add_position_rotation(self, observations):
        state = self._env.sim.get_agent_state(0)
        position = state.position
        rotation = state.rotation
        observations['position'] = position
        observations['rotation'] = rotation
        return observations

    def get_temporal_metrics(self, agg_metrics, count_episodes):
        if count_episodes == 0:
            return self._env.get_metrics()
        else:
            agg_metrics_ = agg_metrics.copy()
            for m, v in agg_metrics.items():
                if isinstance(v, dict):
                    for sub_m, sub_v in v.items():
                        agg_metrics_[m + "/" + str(sub_m)] += sub_v
                else:
                    agg_metrics_[m] += v
            avg_metrics = {k: v / (count_episodes + 1) for k, v in agg_metrics_.items()}
            return avg_metrics

    def local_evaluate(
        self, agent: "Agent", num_episodes: Optional[int] = None
    ) -> Dict[str, float]:
        if num_episodes is None:
            num_episodes = len(self._env.episodes)
        else:
            assert num_episodes <= len(self._env.episodes), (
                "num_episodes({}) is larger than number of episodes "
                "in environment ({})".format(
                    num_episodes, len(self._env.episodes)
                )
            )

        assert num_episodes > 0, "num_episodes should be greater than 0"

        agg_metrics: Dict = defaultdict(float)

        count_episodes = 0
        
        pbar = tqdm(total=num_episodes)
        while count_episodes < num_episodes:
            observations = self._env.reset()
            observations = self.add_position_rotation(observations)

            current_episode = self._env.current_episode

            agent.reset(observations, current_episode)

            while not self._env.episode_over:
                metrics = self.get_temporal_metrics(agg_metrics, count_episodes)
                action = agent.act(observations, metrics)
                observations = self._env.step(action)
                observations = self.add_position_rotation(observations)

            metrics = self._env.get_metrics()
            for m, v in metrics.items():
                if isinstance(v, dict):
                    for sub_m, sub_v in v.items():
                        agg_metrics[m + "/" + str(sub_m)] += sub_v
                else:
                    agg_metrics[m] += v
            count_episodes += 1
            pbar.update(1)

        avg_metrics = {k: v / count_episodes for k, v in agg_metrics.items()}

        return avg_metrics
        
     
    def collect_data(self, agent):
        num_episodes = len(self._env.episodes)
        count_episodes = 0

        pbar = tqdm(total=num_episodes)
        while count_episodes < num_episodes:
            observations = self._env.reset()
            observations = self.add_position_rotation(observations)
            current_episode = self._env.current_episode
            agent.reset(observations, current_episode)

            count_episodes += 1
            if os.path.exists(agent.navigable_positions_path):
                print(f"Navigable positions already exists for {agent.scene_name}")
                agent.add_scene_name()
                continue
            if agent.scene_name in agent.collected_scenes:
                print(f"Scene {agent.scene_name} already collected")
                continue

            valid_frame_cnt = 0
            num_frames = agent.num_collect_frames
            y_ori = self._env.sim.get_agent_state(0).position[1]
            y_offset = [-2.4, -1.2, 0, 1.2, 2.4]

            for y_idx, y_offset in enumerate(tqdm(y_offset)):
                for i in tqdm(range(num_frames)):
                    x = agent.xs[i]
                    z = agent.zs[i]
                    y = y_ori + y_offset

                    agent_pos = np.array([x, y, z])
                    flag_nav = self._env.sim.is_navigable(agent_pos)

                    if flag_nav:
                        agent.add_navigable_position(agent_pos)
                        
                        for idx_theta, theta in enumerate(agent.theta_lst):
                            agent_rot = habitat_sim.utils.common.quat_from_angle_axis(
                                theta, habitat_sim.geo.GRAVITY)
                            observations = self._env.sim.get_observations_at(
                                agent_pos, agent_rot, keep_agent_at_new_pose=False)
                            rgb_img = observations['rgb']
                            depth_img = observations['depth'][:, :, 0]
                            if depth_img.max() <= 1 or depth_img.min() > 5.0:
                                continue
                            
                            agent.save_a_frame(valid_frame_cnt, rgb_img, depth_img, agent_pos, agent_rot)
                            
                            valid_frame_cnt += 1

            agent.add_scene_name()
            agent.save_navigable_positions()
            pbar.update(1)

    
    def evaluate(
        self, agent: "Agent", num_episodes: Optional[int] = None
    ) -> Dict[str, float]:
        r"""..

        :param agent: agent to be evaluated in environment.
        :param num_episodes: count of number of episodes for which the
            evaluation should be run.
        :return: dict containing metrics tracked by environment.
        """

        if self._eval_remote is True:
            return self.remote_evaluate(agent, num_episodes)
        else:
            return self.local_evaluate(agent, num_episodes)
