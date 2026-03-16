import torch

# init tensor[-5, -2, -2, -2]
if __name__ == "__main__":
    a = torch.tensor([-10, -11, -12, -2], dtype=torch.float32)
    print(a.sigmoid())