from cnn_test.TaskDataset import TaskDataset

task = TaskDataset("../datasets/small_20/tasks/task001.json")
input_tensor, output_tensor = task.train[0]
print(input_tensor.shape)
print(output_tensor.shape)