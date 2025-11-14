Task 2;

This is the most important step! The code needs your audio files (.wav) to be in a very specific folder structure on your Google Drive.

1.libraries:

torch, torch.nn, torch.nn.functional: The core PyTorch libraries. These are used to build the neural networks (the Generator and Discriminator), create tensors , and calculate the loss .

torchaudio: The PyTorch library specifically for audio. We use this to load .wav files, create spectrograms (MelSpectrogram), and convert those spectrograms back into audio (GriffinLim).

torch.utils.data.Dataset, torch.utils.data.DataLoader: These are PyTorch's tools for efficiently loading data. We use Dataset to define how to load one file and DataLoader to manage batching, shuffling, and multi-core loading.

tqdm: A simple, powerful library that creates the command-line progress bar you see during training.

matplotlib.pyplot: The standard Python plotting library, used to create the .png image of the spectrograms at the end of each epoch.

IPython.display.Audio, display: Special functions used by Google Colab to create the audio players that let you hear the generated sound directly in your notebook.

2.TrainAudioSpectrogramDataset:

Load Audio: Take a file path.

Create Mel Spectrogram: Transforms the raw audio waveform into a "Mel Spectrogram".

Create Log-Mel Spectrogram: Applies a log function to the spectrogram. This compresses the loudness to be more like human hearing and makes it much more stable for the AI to learn.

Standardize Length: Pads or trims the spectrogram so every single one is the exact same width .

Create Label: Converts the category name into a one-hot vector .

3.CGAN_Generator:

Process: It combines the noise and label, reshapes them into a tiny 3D block, and then uses a series of ConvTranspose2d layers. 

Each ConvTranspose2d layer the block, making it bigger and bigger until it becomes a full sized spectrogram.

Output: A fake log-mel spectrogram.

4.CGAN_Discriminator:

input: It also takes two things:

spec : This can be a real one from the dataset or a fake one from the Generator.
&
y : The one-hot vector for the category the spectrogram claims to be.

Process : a standard Conv2d network.

It first staples the sound and the label together by creating a label map and concatenating it with the spectrogram. The model now sees a 2-channel image.

The final layer collapses the entire analysis into a single number.

Output: A single score. A high score means " REAL spectrogram" A low score means "FAKE".

5.generate_audio_gan:

generate_audio_gan: This is the most important one. It takes the Generator's fake log-mel spectrogram and converts it back into a .wav file.

It does this using torchaudio.transforms.GriffinLim. 

6.train_gan

a)It shows the Detective a batch of real spectrograms (labeled "REAL") and a batch of fake ones (labeled "FAKE"). The Detective learns to tell them apart.

____________________________________________________________________________________________________________________________________________________________

task 1:

1.library:

numpy: For fast numerical operations and array manipulation.

pandas: To create a DataFrame to organize our file paths and labels.

os: To interact with the operating system, find folders, and list files.

librosa: The main library for loading, analyzing, and transforming audio files into features.

tensorflow: The core deep learning framework.

Sequential: The basic model type, a simple linear stack of layers.

Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization: These are the "building blocks" (layers) for our CNN.

to_categorical: A utility to one-hot encode our labels (e.g., convert 2 to [0, 0, 1, 0, 0]).

Adam: The optimizer, which controls how the model learns.

2.get_mel_spectrogram:

librosa.feature.melspectrogram converts the audio into a Mel Spectrogram with 128 Mel bands. This creates a 2D array.

librosa.load opens the file and resamples it to a consistent FIXED_SR of 22,050 Hz.

3.Extracting the Features and Processing the Data:

The code iterates through every row of the train_df. For each file, it calls our get_mel_spectrogram function and stores the resulting 2D spectrogram in the X_features list and the text label in the y_labels list.

The lists X_features and y_labels are converted into large NumPy arrays.

The X array is reshaped to add a "channel" dimension. The shape changes from (samples, 128, 173) to (samples, 128, 173, 1), which is the format a Conv2D layer expects
LabelEncoder: Converts the text labels ("dog_bark", "drilling", etc.) into integer numbers (0, 1, 2, 3, 4).

to_categorical: Converts those integers into one-hot encoded vectors (e.g., 2 becomes [0, 0, 1, 0, 0]).

train_test_split divides the data into an 80% training set (for learning) and a 20% validation set (for testing).

4.model = Sequential:

Flatten(): Takes the final 3D feature block and unrolls it into a single long 1D vector.

Dense(128): A fully-connected "brain" layer that does the final decision-making.

BatchNormalization()

Dropout(0.4): A final, strong dropout to prevent the "brain" from memorizing.

Dense(5, activation='softmax'): The output layer. It outputs a probability distribution across the 5 classes.

5. Training and Compiling:
   
a)EarlyStopping: Watches the val_loss. If the model's "real exam" score doesn't improve for 5 epochs in a row (patience=5), the training is automatically stopped. restore_best_weights=True ensures we keep the model from its single best epoch.

b)ReduceLROnPlateau: Also watches the val_loss. If the score stalls for 3 epochs (patience=3), it "downshifts" the learning rate by 80% (factor=0.2), allowing the model to make smaller, more precise adjustments.

model.fit starts the training process.

epochs=90: The model will train for a maximum of 90 full passes over the data.

batch_size=18: The model will process and learn from 18 audio files at a time.

validation_data=(X_val, y_val): This provides the "real exam" data, which the model uses to test itself after every epoch.
