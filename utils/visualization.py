import cv2
import numpy as np
import torch
import os
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import auc

def get_contour_points(pos, origin, size=20):
    x, y, o = pos
    pt1 = (int(x) + origin[0],
           int(y) + origin[1])
    pt2 = (int(x + size / 1.5 * np.cos(o + np.pi * 4 / 3)) + origin[0],
           int(y + size / 1.5 * np.sin(o + np.pi * 4 / 3)) + origin[1])
    pt3 = (int(x + size * np.cos(o)) + origin[0],
           int(y + size * np.sin(o)) + origin[1])
    pt4 = (int(x + size / 1.5 * np.cos(o - np.pi * 4 / 3)) + origin[0],
           int(y + size / 1.5 * np.sin(o - np.pi * 4 / 3)) + origin[1])

    return np.array([pt1, pt2, pt3, pt4])

def draw_line(start, end, mat, steps=25, w=1):
    for i in range(steps + 1):
        x = int(np.rint(start[0] + (end[0] - start[0]) * i / steps))
        y = int(np.rint(start[1] + (end[1] - start[1]) * i / steps))
        mat[x - w:x + w, y - w:y + w] = 1
    return mat

def update_text(vis_image, text):
    vis_image[52:52+50, 510+60:870-60] = [255, 255, 255]
    if text == 'Exploitation':
        color_X = [0.12156862745098039, 0.47058823529411764, 0.7058823529411765]
    elif text == 'Exploration':
        color_X = [0.7058823529411765, 0.12156862745098039, 0.47058823529411764]
    else:
        color_X = [0.12156862745098039, 0.7058823529411765, 0.47058823529411764]
    
    color = (int(color_X[2]*255), int(color_X[1]*255), int(color_X[0]*255))
    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 1
    thickness = 2
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 480 + (360 - textsize[0]) // 2 + 30
    textY = (50+100 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY), font, fontScale, color, thickness, cv2.LINE_AA)

def init_vis_image(goal_name, legend):
    vis_image = np.ones((655, 1995, 3)).astype(np.uint8) * 255

    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 1
    color = (20, 20, 20)  # BGR
    thickness = 2

    text = f"Instance: {goal_name}"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = (480 - textsize[0]) // 2 + 15
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)

    text = f"Predicted"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 480 + (480 - textsize[0]) // 2 + 15
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)

    text = "Observations"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 960 + (480 - textsize[0]) // 2 + 30
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)

    text = "Map Memory"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 1440 + (480 - textsize[0]) // 2 + 45
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)

    # draw outlines
    color = [100, 100, 100]
    vis_image[49, 15:495] = color
    vis_image[49, 510:990] = color
    vis_image[49, 1005:1485] = color
    vis_image[49, 1500:1980] = color

    vis_image[50:530, 14] = color
    vis_image[50:530, 495] = color
    vis_image[50:530, 509] = color
    vis_image[50:530, 990] = color
    vis_image[50:530, 1004] = color
    vis_image[50:530, 1485] = color
    vis_image[50:530, 1499] = color
    vis_image[50:530, 1980] = color

    vis_image[530, 15:495] = color
    vis_image[530, 510:990] = color
    vis_image[530, 1005:1485] = color
    vis_image[530, 1500:1980] = color

    # draw legend
    lx, ly, _ = legend.shape
    vis_image[537:537 + lx, 600:600 + ly, :] = legend

    return vis_image


def mask_superposition(mask_arr, gt_img_arr):
    """Takes prediction and ground truth {0,1} valued masks."""
    mask_diff = mask_arr * gt_img_arr
    mask_diff = mask_diff[None].repeat(3, 0)
    mask_diff[1] += mask_arr * (1 - gt_img_arr)
    mask_diff[2] += gt_img_arr * (1 - mask_arr)
    mask_diff = (mask_diff >= 1).astype(float)
    mask_diff = torch.from_numpy(mask_diff).type(torch.float32)
    return mask_diff


def plot_roc(fpr_list, tpr_list, dst_dir, labels):
    if len(labels) > 1:
        cmap = plt.get_cmap("viridis")  # Choose any suitable colormap
        norm = mcolors.Normalize(vmin=labels[0], vmax=labels[-1])
        colors = [cmap(norm(label)) for label in labels]
    else:
        colors = ["green"]
    plt.figure()
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    for fpr, tpr, label, color in zip(fpr_list, tpr_list, labels, colors):
        roc_auc = auc(fpr, tpr)
        if len(labels) > 1:
            label = f"t: {label}, ROC: {roc_auc:.2f})"
        else:
            label = f"ROC: {roc_auc:.2f})"
        plt.plot(fpr, tpr, color=color, lw=2, label=label)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(dst_dir, "roc.png"))
    print("ROC:", round(roc_auc, 3))
    plt.close()


def viz_normalization(colors, dim=0, clip=3):
    if len(colors) > 1:
        colors = (colors - colors.mean(dim, keepdim=True)) / colors.std(
            dim, keepdim=True
        )
        if clip > 0:
            colors = colors.clip(-clip, clip)
    colors = (colors - colors.min()) / (colors.max() - colors.min())
    return colors


def apply_colormap(tensor, colormap="winter"):
    """
    Apply a colormap to a tensor of values in the range [0, 1].

    Parameters:
    tensor (torch.Tensor): 1D tensor of values in the range [0, 1].
    colormap (str): Name of the colormap to apply (default: 'viridis').

    Returns:
    torch.Tensor: Tensor with shape (n, 3) where each value is mapped to RGB.
    """
    # Ensure tensor values are in the range [0, 1]
    tensor = torch.clamp(tensor, 0, 1)

    # Get the colormap from matplotlib
    cmap = cm.get_cmap(colormap)

    # Apply colormap
    tensor_colored = torch.tensor(
        cmap(tensor.cpu().numpy())[:, :3], dtype=torch.float32
    ).cuda()  # Discard the alpha channel

    return tensor_colored
