# eth-80

Keras and TensorFlow files for a small convolutional network, plus a short TensorFlow session example.

`example.py` and `CNNs_with_Keras.ipynb` each build a `Sequential` CNN and call `fit_generator` on images from `flow_from_directory`. `Tensorflow_Intro.ipynb` is separate: it evaluates a square and a squared-error gradient with `tf.Session`. It does not train the CNN.

The image files are not in this repository.

## Repository layout

| File | What it contains |
| --- | --- |
| `example.py` | Script that trains the CNN on local `train_set` and `val_set` directories and writes TensorBoard files to `./Graph`. |
| `CNNs_with_Keras.ipynb` | Colaboratory notebook. It downloads an `eth-80.tar.gz` archive, opens one image, builds the CNN, and calls `fit_generator`. |
| `Tensorflow_Intro.ipynb` | Colaboratory notebook. It runs two `tf.Session` examples and does not train a model. |

Both notebooks carry Colab metadata (`name`, version `0.3.2`) and a Python 3 kernelspec. Every code cell has `execution_count` 0 and an empty `outputs` list. Nothing in this repository is a saved training result.

## What the CNN code does

The network in `example.py` and in `CNNs_with_Keras.ipynb` is the same sequence of layers:

1. `Conv2D` with 32 filters of size 3x3, ReLU, then 2x2 max pooling
2. `Conv2D` with 32 filters of size 3x3, ReLU, then 2x2 max pooling
3. `Conv2D` with 64 filters of size 3x3, ReLU, then 2x2 max pooling
4. Flatten, `Dense(64)` and ReLU, `Dense(64)` and ReLU, `Dropout(0.5)`, `Dense(8)` and softmax

Both files compile with `loss='categorical_crossentropy'`, `optimizer='rmsprop'`, and `metrics=['accuracy']`.

These values are hard-coded in both files:

- `img_width, img_height = 128, 128` and `input_shape = (128, 128, 3)`
- `nb_train_samples = 2952`
- `nb_validation_samples = 328`
- `epochs = 50`
- `batch_size = 32`

`steps_per_epoch` and `validation_steps` are those sample counts divided by `batch_size` with integer division. The files do not count files on disk.

Training images use `rescale=1./255`, `shear_range=0.2`, `zoom_range=0.2`, and `horizontal_flip=True`. Validation images are only rescaled. Both generators use `class_mode='categorical'`.

The paths differ:

- `example.py` reads `train_set` and `val_set` in the working directory.
- `CNNs_with_Keras.ipynb` reads `eth-80/train_set` and `eth-80/val_set` after extracting the archive.

The only image path written in the notebook is `eth-80/train_set/dog/dog4/dog4-066-207.png`. The files do not list class names. The model output is `Dense(8)`.

`example.py` logs with Keras `TensorBoard` to `./Graph` (`histogram_freq=0`, `write_graph=True`, `write_images=True`). The notebook constructs `TensorBoardColab` and passes `TensorBoardColabCallback` to `fit_generator`. The notebook also imports `numpy` and `TensorBoard` and does not use those names in later cells.

## How to run

This repository has no dependency list and no pinned versions. The CNN files import standalone Keras (`keras.layers`, `keras.preprocessing.image.ImageDataGenerator`, `fit_generator`). The TensorFlow notebook calls `tf.placeholder`, `tf.Session`, and `tf.gradients` (the TensorFlow 1 graph API).

### `example.py`

Create `train_set/` and `val_set/` yourself, with one subdirectory per class, then from the repository root:

```bash
python example.py
```

The script does not parse arguments. It has no `if __name__ == "__main__"` guard, so executing the file calls `fit_generator` immediately. It does not download data or save weights.

### `CNNs_with_Keras.ipynb`

Run the cells from the top. The download cell runs:

```bash
wget 'https://github.com/sadeepj/eth-80/releases/download/0.0.1/eth-80.tar.gz'
```

The next cell runs `tar xvf eth-80.tar.gz`. Later cells need Pillow, IPython, standalone Keras, and `tensorboardcolab`. This notebook does not describe the archive beyond that URL, the one image path above, and the hard-coded sample counts.

These headings are followed by empty code cells, so the notebook does not do the work the heading names:

- "Test the data feeders" sets `datum = next(train_generator)`. Three empty code cells follow it. The batch is not displayed.
- "Save the weights" has two empty code cells.
- "Make predictions with the trained CNN!" has one empty code cell.

### `Tensorflow_Intro.ipynb`

Run the cells in order on a TensorFlow build that still provides `tf.placeholder` and `tf.Session`.

1. `y = tf.square(x)` and `d = tf.gradients([y], [x])`, then a session with `feed_dict={x: 5.0}`. The following cells only name `y_val` and `d_val`.
2. A 2x2 placeholder, `u = tf.reduce_mean(x)`, `y = u * u`, `loss = 0.5 * (y - t) ** 2.0`, and `diff = tf.gradients([loss], [x])`. The session feed is `x = np.array([[1., 2.], [0, 3.]])` and `t = 3.0`. The following cells only name `loss_val` and `diff_val`.

`keras` is imported and not used. The last code cell is empty. Numeric results are not stored in the file.

## Status and limitations

- There are no tests, no requirements file, and no CI configuration in the repository.
- No weights, TensorBoard event files, or images are committed.
- Sample counts are constants. Nothing here checks them against the directories.
- Class names are not listed. A mismatch between the number of class folders and the 8-unit output would come from the directories you supply, and this repository does not check that.
- The notebook sections listed above are unfinished empty cells.
- `Tensorflow_Intro.ipynb` is an exploratory session snippet. It does not define a training loop.

`.gitignore` lists only paths that are not tracked now: `Graph/` (created by `example.py`), `eth-80.tar.gz` and `eth-80/` (created by the CNN notebook), plus `__pycache__/`, `*.py[cod]`, and `.ipynb_checkpoints/`.
