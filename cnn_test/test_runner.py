import os
import time

import pandas as pd

from TaskDataset import TaskDataset
import torch
import yaml
from solver import Solver
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

device = 'cpu'

ARC_COLORS = {
    0: (0, 0, 0),
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 0, 0),
    4: (255, 255, 0),
    5: (255, 165, 0),
    6: (128, 0, 128),
    7: (255, 0, 255),
    8: (0, 255, 255),
    9: (255, 255, 255),
}

config_to_time = {}

def main():
    # task = TaskDataset("../datasets/small_20/tasks/task001.json")
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device = " + device)
    if device == 'cpu':
        print("WARNING: Using CPU will cause slower train times")
    configs = [
        "config_minimal_task1",
        "config_fullconv_task1",
        "config_unet_task1",
        "config_attention_task1",
        "config_uber_task1",
        "config_transformer_task1"
    ]
    configs = ["config_transformer_task1"]

    tasks = [
        "../datasets/small_20/tasks/task087.json", # Geometric
        "../datasets/small_20/tasks/task016.json",  # Value Mapping
        "../datasets/small_20/tasks/task001.json", # Tiling
        "../datasets/small_20/tasks/task003.json", # Size Change
        "../datasets/small_20/tasks/task006.json", # Logic
    ]
    # tasks = [
    #     "../datasets/small_20/tasks/task001.json"
    # ]

    for task in tasks:
        for config in configs:
            print(f"Running {config} for task {task}")
            run_for_config(config, task)

    for key, value in config_to_time.items():
        print(f"Trained {key} in {value} seconds")

    print("\n\n\n")

    for key, value in sorted(config_to_time.items(), key=lambda x: x[1], reverse=True):
        print(f"Trained {key} in {value} seconds")


def plot_arc_learning_curves(history, save_dir=None, dpi=200, skip_epochs=15):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(7,5), dpi=dpi)
    plt.plot(epochs, history["train_pixel_acc"], label="Train Pixel Acc")
    plt.plot(epochs, history["val_pixel_acc"],   label="Test Pixel Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Pixel Accuracy")
    plt.title("Pixel Accuracy per Epoch")
    plt.grid(True)
    plt.legend()
    # plt.yscale('symlog', linthresh=0.01)

    if save_dir:
        plt.savefig(f"{save_dir}/pixel_accuracy.png")
    else:
        plt.show()
    plt.close()


    plt.figure(figsize=(7,5), dpi=dpi)
    plt.plot(epochs, history["train_exact_acc"], label="Train Exact Acc")
    plt.plot(epochs, history["val_exact_acc"],   label="Test Exact Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Exact Accuracy")
    plt.title("Exact Accuracy per Epoch")
    plt.grid(True)
    plt.legend()
    # plt.yscale('symlog', linthresh=0.01)

    if save_dir:
        plt.savefig(f"{save_dir}/exact_accuracy.png")
    else:
        plt.show()
    plt.close()

    plt.figure(figsize=(7,5), dpi=dpi)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss per Epoch")
    plt.grid(True)
    plt.legend()

    if save_dir:
        plt.savefig(f"{save_dir}/loss.png")
    else:
        plt.show()
    plt.close()

    if save_dir:
        df = pd.DataFrame(history)
        df.index += 1
        df.to_csv(os.path.join(save_dir, "training_history.csv"), index_label="Epoch")



    epochs = range(skip_epochs + 1, len(history["train_loss"]) + 1)
    train_pixel = history["train_pixel_acc"][skip_epochs:]
    val_pixel = history["val_pixel_acc"][skip_epochs:]
    train_exact = history["train_exact_acc"][skip_epochs:]
    val_exact = history["val_exact_acc"][skip_epochs:]

    plt.figure(figsize=(7, 5), dpi=dpi)
    plt.plot(epochs, train_pixel, label="Train Pixel Acc")
    plt.plot(epochs, val_pixel, label="Test Pixel Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Pixel Accuracy")
    plt.title(f"Pixel Accuracy per Epoch (after first {skip_epochs} epochs)")
    plt.grid(True)
    plt.legend()
    if save_dir:
        plt.savefig(f"{save_dir}/pixel_accuracy_zoom.png")
    else:
        plt.show()
    plt.close()

    plt.figure(figsize=(7, 5), dpi=dpi)
    plt.plot(epochs, train_exact, label="Train Exact Acc")
    plt.plot(epochs, val_exact, label="Test Exact Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Exact Accuracy")
    plt.title(f"Exact Accuracy per Epoch (after first {skip_epochs} epochs)")
    plt.grid(True)
    plt.legend()
    if save_dir:
        plt.savefig(f"{save_dir}/exact_accuracy_zoom.png")
    else:
        plt.show()
    plt.close()

def grid_to_image(grid, scale=20):
    H, W = grid.shape
    img = np.zeros((H, W, 3), dtype=np.uint8)

    for c in range(10):
        img[grid == c] = ARC_COLORS[c]

    img = Image.fromarray(img, "RGB")
    img = img.resize((W * scale, H * scale), Image.NEAREST)
    return img

def add_title(img, title, height=30):
    W = img.width
    title_bar = Image.new("RGB", (W, height), (255, 255, 255))
    draw = ImageDraw.Draw(title_bar)
    draw.text((10, 5), title, fill=(0, 0, 0))
    combined = Image.new("RGB", (W, img.height + height), (255, 255, 255))
    combined.paste(title_bar, (0, 0))
    combined.paste(img, (0, height))
    return combined

def save_example(dataset, preds, config_file, i, folder, inval, output, pred):
    os.makedirs(folder, exist_ok=True)

    inp_grid = inval.argmax(0).cpu().numpy()
    out_grid = output.argmax(0).cpu().numpy()
    pred_grid = pred.cpu().numpy()
    inp_img = grid_to_image(inp_grid)
    out_img = grid_to_image(out_grid)
    pred_img = grid_to_image(pred_grid)

    inp_img = add_title(inp_img, "INPUT")
    out_img = add_title(out_img, "TRUE OUTPUT")
    pred_img = add_title(pred_img, "PREDICTION")

    border = 5

    W = inp_img.width + out_img.width + pred_img.width + 2 * border
    H = max(inp_img.height, out_img.height)
    border_img = Image.new("RGB", (border, H), (255, 255, 255))

    combined = Image.new("RGB", (W, H), (0, 0, 0))

    x = 0
    combined.paste(inp_img, (x, 0))
    x += inp_img.width
    combined.paste(border_img, (x, 0))
    x += border
    combined.paste(out_img, (x, 0))
    x += out_img.width
    combined.paste(border_img, (x, 0))
    x += border
    combined.paste(pred_img, (x, 0))

    # Save
    combined.save(f"{folder}/test_{i}.png")
    # print(f"Saved: {folder}/test_{i}.png")

def save_examples_grid(dataset, preds, config_file, inputs, outputs, folder="outputs/", scale=20):
    os.makedirs(folder, exist_ok=True)

    example_imgs = []

    for i in range(len(preds)):
        inp_grid = inputs[i].argmax(0).cpu().numpy()
        out_grid = outputs[i].argmax(0).cpu().numpy()
        pred_grid = preds[i].cpu().numpy()

        inp_img = add_title(grid_to_image(inp_grid, scale), "INPUT")
        out_img = add_title(grid_to_image(out_grid, scale), "TRUE OUTPUT")
        pred_img = add_title(grid_to_image(pred_grid, scale), "PREDICTION")

        H = max(inp_img.height, out_img.height, pred_img.height)
        if inp_img.height < H:
            tmp = Image.new("RGB", (inp_img.width, H), (255, 255, 255))
            tmp.paste(inp_img, (0, 0))
            inp_img = tmp
        if out_img.height < H:
            tmp = Image.new("RGB", (out_img.width, H), (255, 255, 255))
            tmp.paste(out_img, (0, 0))
            out_img = tmp
        if pred_img.height < H:
            tmp = Image.new("RGB", (pred_img.width, H), (255, 255, 255))
            tmp.paste(pred_img, (0, 0))
            pred_img = tmp

        border = 5
        W = inp_img.width + out_img.width + pred_img.width + 2 * border
        row = Image.new("RGB", (W, H), (0, 0, 0))

        x = 0
        row.paste(inp_img, (x, 0))
        x += inp_img.width
        border_img = Image.new("RGB", (border, H), (255, 255, 255))
        row.paste(border_img, (x, 0))
        x += border
        row.paste(out_img, (x, 0))
        x += out_img.width
        row.paste(border_img, (x, 0))
        x += border
        row.paste(pred_img, (x, 0))

        example_imgs.append(row)

    total_height = sum(img.height for img in example_imgs)
    total_width = max(img.width for img in example_imgs)
    combined = Image.new("RGB", (total_width, total_height + 5*(len(example_imgs)-1)), (0, 0, 0))

    y = 0
    for row in example_imgs:
        combined.paste(row, (0, y))
        y += row.height + 5

    combined.save(f"{folder}/all_examples.png")
    print(f"Saved combined image: {folder}/all_examples.png")

def run_for_config(config_file1, task_file):
    config_file = "configs/" + config_file1 + ".yaml"

    print("Training a model using configuration file " + config_file + " task " + task_file)

    with open(config_file, "r") as read_file:
      config = yaml.safe_load(read_file)

    config['data']['train_file'] = task_file
    task_name = os.path.splitext(os.path.basename(task_file))[0]
    config_file1 = f"{config_file1.split("_")[0]}_{config_file1.split("_")[1]}_{task_name}"

    kwargs = {}
    for key in config:
      for k, v in config[key].items():
        if k != 'description':
          kwargs[k] = v

    kwargs['device'] = device
    kwargs['path_prefix'] = ""

    print(kwargs)

    solver = Solver(**kwargs)
    start = time.time()
    solver.train()
    end = time.time() - start
    print(f"Trained {config_file1} in {end} seconds")
    config_to_time[f"{config_file1}"] = end
    folder = f"outputs/{config_file1}"
    os.makedirs(folder, exist_ok=True)

    plot_arc_learning_curves(solver.history, folder)

    inputs = torch.cat([
        solver.dataset.orig_train_inputs[1:2],
        solver.dataset.orig_test_inputs,
        solver.dataset.orig_arc_inputs[0:6]
    ], dim=0)
    outputs = torch.cat([
        solver.dataset.orig_train_outputs[1:2],
        solver.dataset.orig_test_outputs,
        solver.dataset.orig_arc_outputs[0:6]
    ], dim=0)

    predictions, predictions_raw = solver.run_test(inputs)

    for i in range(len(predictions)):
        # if i == 0:
            # print(f"\tinput={solver.dataset.orig_train_inputs[i]}")
            # print(f"\tpredictions={predictions[i]}\n\tactual={solver.dataset.orig_train_outputs[i].argmax(0)}\n\n")
            # print(f"\traw predictions={predictions_raw[i]}\n\traw actual={solver.dataset.orig_train_outputs[i]}\n\n")
        inval = inputs[i]
        output = outputs[i]
        pred = predictions[i]
        save_example(solver.dataset, predictions, config_file, i, folder, inval, output, pred)

    save_examples_grid(solver.dataset, predictions, config_file, inputs, outputs, folder=folder)

if __name__ == "__main__":
    main()