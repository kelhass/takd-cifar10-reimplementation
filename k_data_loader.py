import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from pathlib import Path

NUM_WORKERS = 0
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR.parent / "data"
SEED = 31 # change seed here, in k_train_teacher.py, k_train_student.py

def seed_everything(seed): # seed everything for reproducibility
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False
	if torch.mps.is_available():
		torch.mps.manual_seed(seed)


def get_cifar(dataset_dir=DATA_DIR, batch_size=128, crop=False, seed=SEED, download = True): # batch size and crop from paper
	seed_everything(seed)
	
	# normalization mean and std from repo
	normalize = transforms.Normalize(mean=[0.507, 0.487, 0.441], std=[0.267, 0.256, 0.276])
	simple_transform = transforms.Compose([transforms.ToTensor(), normalize])
	
	if crop is True:
		train_transform = transforms.Compose([
			transforms.RandomCrop(32, padding=4),
			transforms.RandomHorizontalFlip(),
			transforms.ToTensor(),
			normalize
		])
	else:
		train_transform = simple_transform

	# download=True lets torchvision download CIFAR-10 if it is not already present
	trainset = torchvision.datasets.CIFAR10(root=dataset_dir, train=True, download=download, transform=train_transform)
	testset = torchvision.datasets.CIFAR10(root=dataset_dir, train=False, download=download, transform=simple_transform)
	
	generator = torch.Generator()
	generator.manual_seed(seed)

	trainloader = torch.utils.data.DataLoader(trainset,
										   batch_size=batch_size,
										   num_workers=NUM_WORKERS,
										   pin_memory=False,
										   shuffle=True,
										   generator=generator)
	testloader = torch.utils.data.DataLoader(testset,
										  batch_size=batch_size,
										  num_workers=NUM_WORKERS,
										  pin_memory=False,
										  shuffle=False)
	
	return trainloader, testloader

if __name__ == "__main__":
	trainloader, testloader = get_cifar()
	images, labels = next(iter(trainloader))

	print("Loaded successfully!")
	print("Training dataset size:", len(trainloader.dataset))
	print("Test dataset size:", len(testloader.dataset))
	print("Images shape:", images.shape)
	print("Labels shape:", labels.shape)
