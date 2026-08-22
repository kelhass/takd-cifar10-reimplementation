# NOTES
- random seed:
  - main repo sets `torch.manual_seed()` and `torch.cuda.manual_seed()` but does not seed Python's `random`, `Numpy`, `DataLoader` workers, or set deterministic `CUDA/cuDNN` behavior
- teacher inference during distillation
  - main repo does not set `torch.no_grad()`
    - teacher is in eval mode but PyTorch may still build a computation graph through the teacher
- `nni`
  - main repo relies on `nni`, which is used for hyperparameter optimization, model compression, architecture search, and feature engineering
  - **see how it's used and if it's feasible for reimplementation**
- `my_plain_cnn.py` layer sizes
  - for each convolutional layer, the feature map is updated by `previous_layer_size = h * w * d` but only `d` is updated
  - for each MaxPool layer, only h and w are updated

# `k_train_teacher.py`
- testing devices: lr=0.01, seed=31, temp=5, lambda=0.5, epochs=1
  - conclusion: mps seems reproducible and is significantly quicker, all network sizes initialize with accuracy > 10% (better than random choice)
  - device=cpu
    - plain2 = 57.89%
    - plain4 = 63.02%
    - plain6 = 63.61%
    - plain8 = 59.86%
    - plain10 = 63.57%
  - device=mps (run 1)
    - plain2 = 57.06%
    - plain4 = 62.41%
    - plain6 = 60.94%
    - plain8 = 58.04%
    - plain10 = 67.97%
  - device=mps (run2)
    - plain2 = 57.06%
    - plain4 = 62.41%
    - plain6 = 60.94%
    - plain8 = 58.04%
    - plain10 = 67.97%
- training teachers size 2, 4, 6, 8, 10
  - lr=0.01, seed=31, temp=5, lambda=0.5, epochs=150, device=mps
  - 26Jul26 @ 1:10 PM
  - epoch:
    - plain2 = epoch 36
    - plain4 = epoch 17
    - plain6 = epoch 89
    - plain8 = epoch 121
    - plain10 = epoch 127
  - accuracy:
    - plain2 = 70.28%
    - plain4 = 75.05%
    - plain6 = 80.53%
    - plain8 = 82.96%
    - plain10 = 86.20%

# fixed student BLKD (figure 2 in paper)
- lr=0.01, seed=31, temp=5, lambda=0.5, epochs=150, device=mps
  - 26Jul26 @ ~2:30 PM
  - distilled plain2 student from plain4, plain6, plain8, plain10 teachers
  - results saved in `blkd_fixedstudent_results.json` and indicate that plane8 teacher is the best
  - accuracy of student from
    - NOKD: 70.28%
    - plain4 = 72.1%
    - plain6 = 72.15% (best in paper)
    - plain8 = 72.22% (best)
    - plain10 = 70.83%
  
# fixed teacher BLKD (figure 3 in paper)
- lr=0.01, seed=31, temp=5, lambda=0.5, epochs=150, device=mps
- 26Jul26 @ ~4 PM
- distilled plain4, plain6, and plain8 students from plain10 teacher
- accuracy of student size:
  - plain4 = 78.09% (biggest gain and matches paper)
  - plain6 = 81.85%
  - plain8 = 83.63%

# TAKD with plain2 student, plain10 teacher, and varied TA
- lr=0.01, seed=31, temp=5, lambda=0.5, epochs=150, device=mps
- 26Jul26 @ ~ 5:30 PM
- student accuracy when distilled with TA size:
  - plain4 = 72.22% (best in paper)
  - plain6 = 72.34% (best)
  - plain8 = 71.04%

# figure 4 - optimal TA accuracy is the mean accuracy between student and teacher
- mean of plain2 and plain10 teacher accuracy is 78.24%
- plain4 TA plain2 student accuracy is 78.09% which matches this
- my results suggest plain6 TA is better

# hyperparameter tuning TA=4
- lr = 0.01, epochs = 150, device = mps
- 03Aug26 @ 7:05 AM - 10:40 AM
- improved TA=4 accuracy above TA=6 (before TA=6 tuning)
- best accuracy: 72.48%
- hyperparameters: lambda = 0.3, T=5, seed=20

# hyperparameter tuning TA=6
- lr = 0.01, epochs = 150, device = mps
- 03Aug26 @ 6:10 PM - 04Aug26 @ 3:50 AM
- improved TA=6 accuracy above the tuned TA=4
- best accuracy = 72.53%

# hyperparameter tuning TA=8
- lr = 0.01, epochs = 150, device = mps
- 04Aug @ 6 AM - 11:15 AM
- still the worst performance of the 3 TA sizes
- best accuracy = 72.37%

# recreate figure 5 of iterative TAKD with multiple TAs
- plain10 -> plain6 -> plain4 -> plain2
- plain10 -> plain8 -> plain4 -> plain2
- plain10 -> plain8 -> plain6 -> plain2
- plain10 -> plain8 -> plain6 -> plain4 -> plain2
- need to train:
  - plain10 -> plain6 -> plain4
  - plain10 -> plain6 -> plain4 -> plain2
  - plain10 -> plain8 -> plain4
  - plain10 -> plain8 -> plain4 -> plain2
  - plain10 -> plain8 -> plain6
  - plain10 -> plain8 -> plain6 -> plain2
  - plain10 -> plain8 -> plain6 -> plain4
  - plain10 -> plain8 -> plain6 -> plain4 -> plain2
- started 05Aug26 @ 7:15 AM


# try to get optimal performance for TAKD plain10 -> plain4 -> plain2
- 