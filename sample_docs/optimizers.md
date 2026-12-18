# Optimizers for training neural networks

## Gradient descent

Gradient descent updates every weight by taking a small step against the gradient of the loss. The size of the step is set by the learning rate. If the learning rate is too large the loss can bounce around or blow up. If it is too small, training is very slow.

Batch gradient descent computes the gradient on the whole training set before each update. This gives a stable direction but is expensive for large datasets.

Stochastic gradient descent (SGD) updates the weights after every single example. Updates are cheap but noisy. Mini-batch gradient descent sits in between: it uses a small batch, such as 32 or 64 examples, for each update and is what most deep learning libraries use by default.

## Momentum

Momentum keeps a running average of past gradients, called the velocity, and moves the weights along it. This helps the optimizer roll through flat regions and damps the zig-zag motion in narrow valleys. A typical momentum value is 0.9, which means about ninety percent of the previous velocity is carried forward.

Nesterov accelerated gradient is a variant of momentum. It first takes a look-ahead step using the current velocity and then computes the gradient at that look-ahead point, which often gives a better correction.

## Adaptive learning rates

AdaGrad gives each parameter its own learning rate. It divides by the square root of the sum of all past squared gradients, so parameters that get large gradients slow down. The problem is that this sum only grows, so the learning rate can shrink until learning stops.

RMSProp fixes this by using an exponentially decaying average of squared gradients instead of the full sum. Old gradients are slowly forgotten, so the learning rate does not keep shrinking.

## Adam

Adam combines momentum and RMSProp. It keeps a decaying average of past gradients (the first moment) and a decaying average of past squared gradients (the second moment). Because both averages start at zero, Adam applies bias correction in the early steps. Common default values are beta1 = 0.9, beta2 = 0.999 and a learning rate of 0.001.

AdamW is a version of Adam that applies weight decay directly to the weights instead of adding it to the gradient. It is the usual choice for training transformer models.

## Learning rate schedules

A learning rate schedule changes the learning rate during training. Step decay lowers it by a fixed factor every few epochs. Cosine decay lowers it smoothly along a cosine curve. Warmup starts with a very small learning rate and increases it over the first steps, which keeps early updates from being too large when weights are still random.
