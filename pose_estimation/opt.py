import configargparse


def parse_args():
    parser = configargparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--train_config",
        type=str,
        default="/home/mmvc/robot/yijie/code/6dgs/train_configs/original.yaml",
        help="train config file",
    )

    args = parser.parse_args()
    return args
