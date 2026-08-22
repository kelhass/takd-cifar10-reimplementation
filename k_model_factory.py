from k_plain_cnn import ConvNetMaker, plain_cifar10_book

def create_cnn_model(name):
    name = name.lower()

    if not name.startswith("plain"):
        raise ValueError("Model name must start wuth 'plain'.")

    plain_size = name[5:] # extracts the number after "plain" to determine the size of the model
    model_spec = plain_cifar10_book.get(plain_size) # retrieves the model specification from the plain_cifar10_book dictionary based on the extracted size

    if model_spec is None: # error handling for unsupported model sizes
        raise ValueError("Only plain2, plain4, plain6, plain8, and plain10 are supported.")

    model = ConvNetMaker(model_spec)
    
    return model

if __name__ == "__main__":
    student_model = create_cnn_model("plain2")
    teacher_model = create_cnn_model("plain6")

    print("Student model created:")
    print(student_model)

    print("\nTeacher model created:")
    print(teacher_model)