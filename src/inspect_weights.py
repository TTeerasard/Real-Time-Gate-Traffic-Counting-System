import torch

# Load the model
model_path = r"D:\SCIUS Project\ENV\final.pt"  # Change this to your actual file path
model = torch.load(model_path, map_location=torch.device('cpu'))

# Check model keys
print(model.keys())  # Look for keys related to hyperparameters
print(model["training_args"])  # Example key, might be different
