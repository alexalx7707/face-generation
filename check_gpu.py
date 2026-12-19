import time
import torch

print("PyTorch version:", torch.__version__)
print("GPU available:  ", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name:       ", torch.cuda.get_device_name(0))

    # Speed test: multiply two big 4000x4000 grids of numbers.
    # Neural networks are mostly made of operations like this.
    a = torch.randn(4000, 4000)
    b = torch.randn(4000, 4000)

    start = time.time()
    a @ b                                  # on the CPU
    print(f"CPU: {time.time() - start:.3f} s")

    a, b = a.to("cuda"), b.to("cuda")      # copy the numbers to the GPU
    a @ b                                  # first run "warms up" the GPU
    torch.cuda.synchronize()
    start = time.time()
    a @ b                                  # on the GPU
    torch.cuda.synchronize()               # wait until the GPU is actually done
    print(f"GPU: {time.time() - start:.3f} s")
