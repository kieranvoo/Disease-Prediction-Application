import sys
import importlib.util
import torch

def check_package(package_name):
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        print(f"Package '{package_name}' is NOT installed.")
        return False
    else:
        print(f"Package '{package_name}' is installed.")
        return True

def main():
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")

    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"CUDA device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  Device {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("Warning: CUDA not available. GPU acceleration won't be used.")

    # Check required packages
    required_packages = ['sacremoses', 'tabulate', 'transformers', 'torch']
    all_installed = True
    for pkg in required_packages:
        if not check_package(pkg):
            all_installed = False

    if not all_installed:
        print("\nPlease install missing packages using:")
        print("pip install " + " ".join([pkg for pkg in required_packages if importlib.util.find_spec(pkg) is None]))
    else:
        print("All required packages are installed.")

    print("\nEnvironment check complete.")

if __name__ == "__main__":
    main()
