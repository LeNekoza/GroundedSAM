import torch
def main():
  if torch.cuda.is_available():
      print("Using CUDA")
  else:
      print("Using CPU")

main()