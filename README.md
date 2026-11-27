# Vada Pav vs Burger Classifier

A convolutional neural network (TensorFlow/Keras) that tells a **vada pav** from a **burger** in a photo.

## Dataset
`Vada_pav/` holds 1,161 images in two class folders:

| Class    | Images |
|----------|-------:|
| burger   | 475    |
| vada pav | 686    |

80% is used for training (929 images) and 20% for validation (232 images). The split uses a fixed seed so it can be reproduced.

## Model
- Input: 64×64 RGB, rescaled to [0, 1] inside the model
- Augmentation during training: random horizontal flip, rotation (±10%), zoom (±10%)
- 3 × (Conv2D → MaxPool) blocks with 32/64/128 filters
- Flatten → Dropout(0.5) → Dense(64, ReLU) → Dense(1, sigmoid)
- Adam optimiser, binary cross-entropy loss
- Early stopping on validation loss (patience 6); the best weights are restored

## Results (validation set, 232 images)
**Accuracy: 89.2%**, validation loss 0.272 (best epoch 17 of 23)

| true \ predicted | burger | vada pav |
|------------------|-------:|---------:|
| burger           | 97     | 4        |
| vada pav         | 21     | 110      |

- burger: precision 0.82, recall 0.96
- vada pav: precision 0.97, recall 0.84

Training curves are in `training_history.png`.

## How to run
```bash
pip install tensorflow matplotlib
python vdpaw.py                       # train, evaluate, save model and plot
python vdpaw.py --predict photo.jpg   # classify one image
```

## Files
- `vdpaw.py`: training, evaluation and prediction script
- `burger_vadapav_model.keras`: trained model
- `burger_vadapav_model_prep_test_1.keras`: earlier prototype model (grayscale)
- `training_history.png`: accuracy and loss curves

## Limitations and next steps
- The dataset is small, and images are low resolution, so validation accuracy changes from epoch to epoch.
- The model mislabels more vada pav as burger than the reverse. Class weights or more burger data would help.
- Transfer learning (for example MobileNetV2) would likely push accuracy above 95%.
