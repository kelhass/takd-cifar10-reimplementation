import torch
import torch.nn as nn

class ConvNetMaker(nn.Module): # simple (plain) convolutional neural network

	def __init__(self, layers): # accepts list of layer types and constructs CNN
		
		super(ConvNetMaker, self).__init__() # parent constructor
		self.conv_layers = [] # to store convolutional layers
		self.fc_layers = [] # to store fully connected layers
		h, w, d = 32, 32, 3 # initial height, width, depth of input image (32x32 pixels, 3 color channels)
		previous_layer_filter_count = 3 # CIFAR-10 images have 3 channels (RGB)
		previous_layer_size = h * w * d # initial size of the feature map
		num_fc_layers_remained = len([1 for l in layers if l.startswith('FC')]) # counts how many fully connected layers
		for layer in layers: # iterates through list of layers
			if layer.startswith('Conv'): # defines convolutional layer
				filter_count = int(layer[4:]) # extracts number after "Conv" to determine number of filters
				self.conv_layers += [nn.Conv2d(previous_layer_filter_count, filter_count, kernel_size=3, padding=1),
									 nn.BatchNorm2d(filter_count), nn.ReLU(inplace=True)] # adds 3 layers: conv, batch norm, ReLU
				previous_layer_filter_count = filter_count # updates number of filters for next layer
				d = filter_count # updates depth of feature map
				previous_layer_size = h * w * d # updates size of feature map
			elif layer.startswith('MaxPool'): # defines max pooling layer
				self.conv_layers += [nn.MaxPool2d(kernel_size=2, stride=2)] # max pooling layer that halves the image height and width
				h, w = int(h / 2.0), int(w / 2.0) # updates tracked spatial dimensions
				previous_layer_size = h * w * d # updates size of feature map
			elif layer.startswith('FC'): # defines fully connected layer
				num_fc_layers_remained -= 1 # decrements count of remaining fully connected layers
				current_layer_size = int(layer[2:]) # extracts number after "FC" to determine size of fully connected layer
				if num_fc_layers_remained == 0: # checks whether this is the last fully connected layer
					self.fc_layers += [nn.Linear(previous_layer_size, current_layer_size)] # final linear layer (no Relu)
				else:
					self.fc_layers += [nn.Linear(previous_layer_size, current_layer_size), nn.ReLU(inplace=True)] # adds linear layer followed by ReLU activation
				previous_layer_size = current_layer_size # updates size of feature map for next layer
		
		conv_layers = self.conv_layers # stores convolutional layers in a sequential container
		fc_layers = self.fc_layers # stores fully connected layers in a sequential container
		self.conv_layers = nn.Sequential(*conv_layers) # converts to PyTorch sequential containers
		self.fc_layers = nn.Sequential(*fc_layers) # converts to PyTorch sequential containers
	
	def forward(self, x): # forward pass through the network
		x = self.conv_layers(x)
		x = x.view(x.size(0), -1) # flattens image before sending to fully connected layer
		x = self.fc_layers(x)
		return x

plain_cifar10_book = {
	'2': ['Conv16', 'MaxPool', 'Conv16', 'MaxPool', 'FC10'],
	'4': ['Conv16', 'Conv16', 'MaxPool', 'Conv32', 'Conv32', 'MaxPool', 'FC10'],
	'6': ['Conv16', 'Conv16', 'MaxPool', 'Conv32', 'Conv32', 'MaxPool', 'Conv64', 'Conv64', 'MaxPool', 'FC10'],
	'8': ['Conv16', 'Conv16', 'MaxPool', 'Conv32', 'Conv32', 'MaxPool', 'Conv64', 'Conv64', 'MaxPool',
		  'Conv128', 'Conv128','MaxPool', 'FC64', 'FC10'],
	'10': ['Conv32', 'Conv32', 'MaxPool', 'Conv64', 'Conv64', 'MaxPool', 'Conv128', 'Conv128', 'MaxPool',
		   'Conv256', 'Conv256', 'Conv256', 'Conv256' , 'MaxPool', 'FC128' ,'FC10'],
}

if __name__ == "__main__":
	student_layers = plain_cifar10_book["2"]
	teacher_layers = plain_cifar10_book["6"]

	student_model = ConvNetMaker(student_layers)
	teacher_model = ConvNetMaker(teacher_layers)

	print("Student model:")
	print(student_model)

	print("\nTeacher model:")
	print(teacher_model)

	dummy_images = torch.randn(4, 3, 32, 32)
	student_outputs = student_model(dummy_images)
	teacher_outputs = teacher_model(dummy_images)

	print("Student output shape:", student_outputs.shape)
	print("Teacher output shape:", teacher_outputs.shape)