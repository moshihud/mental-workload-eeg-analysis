import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# Load the MATLAB file containing EEG data and labels
mat_contents = scipy.io.loadmat('WLDataCW.mat')
eeg_data_raw = mat_contents['data']
eeg_labels_raw = mat_contents['label']

# Preprocess data for CNN-LSTM by transposing to (n_trials, n_channels, n_samples)
eeg_data_cnn_lstm = np.transpose(eeg_data_raw, (2, 0, 1))
eeg_labels_cnn_lstm = eeg_labels_raw.flatten()

print("CNN-LSTM - Raw Data shape (trials, channels, samples):", eeg_data_cnn_lstm.shape)
print("CNN-LSTM - Labels shape:", eeg_labels_cnn_lstm.shape)

# Define segmentation parameters
SAMPLING_RATE = 128
SEGMENT_LENGTH = 64  # Number of samples per segment
n_trials, n_channels, n_samples = eeg_data_cnn_lstm.shape
segments_per_trial = n_samples // SEGMENT_LENGTH

# Segment each trial into fixed-length windows
segmented_trials = []
for trial in eeg_data_cnn_lstm:
    trial_segments = []
    for seg_idx in range(segments_per_trial):
        start_idx = seg_idx * SEGMENT_LENGTH
        end_idx = start_idx + SEGMENT_LENGTH
        trial_segments.append(trial[:, start_idx:end_idx])
    segmented_trials.append(np.array(trial_segments))

# Convert to numpy array with shape: (n_trials, segments_per_trial, n_channels, SEGMENT_LENGTH)
segmented_trials = np.array(segmented_trials)
print("CNN-LSTM - Segmented Data shape:", segmented_trials.shape)

# Add a channel dimension for CNN input
# New shape becomes (n_trials, segments_per_trial, 1, n_channels, SEGMENT_LENGTH)
segmented_trials = segmented_trials[:, :, np.newaxis, :, :]

# Convert data and labels to PyTorch tensors
x_tensor_cnn_lstm = torch.tensor(segmented_trials, dtype=torch.float32)
# Convert labels to float tensor (assuming binary classification) and add extra dimension
y_tensor_cnn_lstm = torch.tensor(eeg_labels_cnn_lstm, dtype=torch.float32)
dataset_cnn_lstm = TensorDataset(x_tensor_cnn_lstm, y_tensor_cnn_lstm.unsqueeze(1))

# Split dataset into training and testing sets (80-20 split)
train_size = int(0.8 * len(dataset_cnn_lstm))
test_size = len(dataset_cnn_lstm) - train_size
cnn_lstm_train_dataset, cnn_lstm_test_dataset = random_split(dataset_cnn_lstm, [train_size, test_size])
cnn_lstm_train_loader = DataLoader(cnn_lstm_train_dataset, batch_size=16, shuffle=True)
cnn_lstm_test_loader = DataLoader(cnn_lstm_test_dataset, batch_size=16, shuffle=False)

class HybridCnnLstmModel(nn.Module):
    """
    Hybrid CNN-LSTM model for EEG classification using segmented data.

    Parameters:
        num_channels (int): Number of EEG channels.
        segment_length (int): Number of samples per segment.
        num_segments (int): Number of segments per trial.
        lstm_hidden_size (int, optional): Number of features in the hidden state of the LSTM. Default is 32.

    Returns:
        Output probabilities for each trial after processing through CNN and LSTM layers.
    """
    def __init__(self, num_channels, segment_length, num_segments, lstm_hidden_size=32):
        super(HybridCnnLstmModel, self).__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Downsample by factor of 2
            nn.Dropout(0.25),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )
        # Calculate CNN output size after two pooling layers
        cnn_output_size = 32 * (num_channels // 4) * (segment_length // 4)
        self.lstm_layers = nn.LSTM(input_size=cnn_output_size, hidden_size=lstm_hidden_size, 
                                   batch_first=True, num_layers=2, dropout=0.5)
        self.fc_layer = nn.Linear(lstm_hidden_size, 1)

    def forward(self, x):
        """
        Forward pass for the Hybrid CNN-LSTM model.

        Parameters:
            x (torch.Tensor): Input tensor of shape (batch_size, num_segments, 1, num_channels, segment_length).

        Returns:
            torch.Tensor: Output tensor with probabilities for each trial.
        """
        batch_size, num_segments, _, num_channels, segment_length = x.size()
        # Reshape to process each segment individually through the CNN
        x = x.view(batch_size * num_segments, 1, num_channels, segment_length)
        cnn_features = self.cnn_layers(x)
        cnn_features = cnn_features.view(batch_size, num_segments, -1)
        # Process the sequence of CNN features with the LSTM; take the output from the last time step
        lstm_output, _ = self.lstm_layers(cnn_features)
        final_features = lstm_output[:, -1, :]
        logits = self.fc_layer(final_features)
        return torch.sigmoid(logits)

# Instantiate and train the Hybrid CNN-LSTM model
cnn_lstm_model = HybridCnnLstmModel(num_channels=n_channels, segment_length=SEGMENT_LENGTH, num_segments=segments_per_trial)
print(cnn_lstm_model)

# Define loss function and optimizer for the CNN-LSTM model
criterion_cnn_lstm = nn.BCELoss()
optimizer_cnn_lstm = optim.Adam(cnn_lstm_model.parameters(), lr=0.001)

num_epochs_cnn_lstm = 10
for epoch in range(num_epochs_cnn_lstm):
    cnn_lstm_model.train()
    epoch_loss = 0.0
    for batch_data, batch_labels in cnn_lstm_train_loader:
        optimizer_cnn_lstm.zero_grad()
        predictions = cnn_lstm_model(batch_data)
        loss = criterion_cnn_lstm(predictions, batch_labels)
        loss.backward()
        optimizer_cnn_lstm.step()
        epoch_loss += loss.item() * batch_data.size(0)
    avg_epoch_loss = epoch_loss / len(cnn_lstm_train_loader.dataset)
    print(f"CNN-LSTM Epoch {epoch+1}/{num_epochs_cnn_lstm}, Loss: {avg_epoch_loss:.4f}")

# Evaluate the CNN-LSTM model on the test set
cnn_lstm_model.eval()
correct_cnn_lstm = 0
total_cnn_lstm = 0
with torch.no_grad():
    for batch_data, batch_labels in cnn_lstm_test_loader:
        predictions = cnn_lstm_model(batch_data)
        predicted_labels = (predictions >= 0.5).float()
        correct_cnn_lstm += (predicted_labels == batch_labels).sum().item()
        total_cnn_lstm += batch_labels.size(0)
test_accuracy_cnn_lstm = (correct_cnn_lstm / total_cnn_lstm) * 100
print(f"CNN-LSTM Test Accuracy: {test_accuracy_cnn_lstm:.2f}%")

# Preprocess data for EEGNet by transposing to (n_trials, n_channels, n_samples)
eeg_data_eegnet = np.transpose(eeg_data_raw, (2, 0, 1))
eeg_labels_eegnet = eeg_labels_raw.flatten()

print("EEGNet - Data shape (trials, channels, samples):", eeg_data_eegnet.shape)
print("EEGNet - Labels shape:", eeg_labels_eegnet.shape)

# Add a channel dimension: new shape becomes (n_trials, 1, n_channels, n_samples)
eeg_data_eegnet = np.expand_dims(eeg_data_eegnet, axis=1)

# Encode labels for multi-class classification in EEGNet
label_encoder = LabelEncoder()
eeg_labels_eegnet = label_encoder.fit_transform(eeg_labels_eegnet)
num_classes = len(np.unique(eeg_labels_eegnet))

# Split data into training and testing sets (80-20 split)
x_train_eegnet, x_test_eegnet, y_train_eegnet, y_test_eegnet = train_test_split(
    eeg_data_eegnet, eeg_labels_eegnet, test_size=0.2, random_state=42
)

# Convert to PyTorch tensors
x_train_eegnet = torch.tensor(x_train_eegnet, dtype=torch.float32)
x_test_eegnet = torch.tensor(x_test_eegnet, dtype=torch.float32)
y_train_eegnet = torch.tensor(y_train_eegnet, dtype=torch.long)
y_test_eegnet = torch.tensor(y_test_eegnet, dtype=torch.long)

eegnet_train_loader = DataLoader(TensorDataset(x_train_eegnet, y_train_eegnet), batch_size=32, shuffle=True)
eegnet_test_loader = DataLoader(TensorDataset(x_test_eegnet, y_test_eegnet), batch_size=32, shuffle=False)

class EEGNet(nn.Module):
    """
    EEGNet model for EEG classification on full-trial data.

    Parameters:
        num_classes (int): Number of output classes.
        chans (int): Number of EEG channels.
        samples (int): Number of time samples.
        dropout_rate (float, optional): Dropout rate for regularization. Default is 0.5.
        kern_length (int, optional): Length of the temporal convolution kernel. Default is 64.
        f1 (int, optional): Number of temporal filters in the first block. Default is 8.
        d (int, optional): Depth multiplier for the first block. Default is 2.
        f2 (int, optional): Number of pointwise filters in the second block. Default is 16.

    Returns:
        torch.Tensor: Logits for each input trial.
    """
    def __init__(self, num_classes, chans, samples, dropout_rate=0.5, kern_length=64, f1=8, d=2, f2=16):
        super(EEGNet, self).__init__()
        # First block: temporal convolution followed by depthwise spatial convolution
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, kern_length), padding=(0, kern_length // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, kernel_size=(chans, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout_rate)
        )
        # Second block: separable convolution (depthwise then pointwise)
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, kernel_size=(1, 16), padding=(0, 16 // 2), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout_rate)
        )
        # Compute flattened feature size using a dummy input for dimension inference
        dummy_input = torch.zeros(1, 1, chans, samples)
        dummy_output = self.block2(self.block1(dummy_input))
        flat_size = dummy_output.view(1, -1).size(1)
        self.fc = nn.Linear(flat_size, num_classes)
        
    def forward(self, x):
        """
        Forward pass for the EEGNet model.

        Parameters:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, chans, samples).

        Returns:
            torch.Tensor: Logits for each trial.
        """
        x = self.block1(x)
        x = self.block2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# Instantiate and train the EEGNet model
_, _, n_channels_eegnet, n_samples_eegnet = x_train_eegnet.shape
eegnet_model = EEGNet(num_classes=num_classes, chans=n_channels_eegnet, samples=n_samples_eegnet)
criterion_eegnet = nn.CrossEntropyLoss()
optimizer_eegnet = optim.Adam(eegnet_model.parameters(), lr=0.001)

num_epochs_eegnet = 50
for epoch in range(num_epochs_eegnet):
    eegnet_model.train()
    running_loss = 0.0
    for batch_data, batch_labels in eegnet_train_loader:
        optimizer_eegnet.zero_grad()
        outputs = eegnet_model(batch_data)
        loss = criterion_eegnet(outputs, batch_labels)
        loss.backward()
        optimizer_eegnet.step()
        running_loss += loss.item() * batch_data.size(0)
    epoch_loss = running_loss / len(eegnet_train_loader.dataset)
    print(f"EEGNet Epoch {epoch+1}/{num_epochs_eegnet}, Loss: {epoch_loss:.4f}")

# Evaluate the EEGNet model on the test set
eegnet_model.eval()
correct_eegnet = 0
total_eegnet = 0
with torch.no_grad():
    for batch_data, batch_labels in eegnet_test_loader:
        outputs = eegnet_model(batch_data)
        _, predicted = torch.max(outputs.data, 1)
        total_eegnet += batch_labels.size(0)
        correct_eegnet += (predicted == batch_labels).sum().item()
test_accuracy_eegnet = (correct_eegnet / total_eegnet) * 100
print(f"EEGNet Test Accuracy: {test_accuracy_eegnet:.2f}%")

print("\nModel Accuracy Analysis:")
print(f"Hybrid CNN-LSTM Model Test Accuracy: {test_accuracy_cnn_lstm:.2f}%")
print(f"EEGNet Model Test Accuracy: {test_accuracy_eegnet:.2f}%")

if test_accuracy_cnn_lstm > test_accuracy_eegnet:
    print("The CNN-LSTM model outperforms the EEGNet model on this dataset.")
elif test_accuracy_cnn_lstm < test_accuracy_eegnet:
    print("The EEGNet model outperforms the CNN-LSTM model on this dataset.")
else:
    print("Both models achieve the same accuracy on this dataset.")

models = ['Hybrid CNN-LSTM', 'EEGNet']
accuracies = [test_accuracy_cnn_lstm, test_accuracy_eegnet]

plt.figure(figsize=(8, 6))
bars = plt.bar(models, accuracies, color=['blue', 'green'])
plt.ylabel('Test Accuracy (%)')
plt.title('Model Accuracy Comparison')
plt.ylim(0, 100)
# Annotate each bar with the corresponding accuracy value
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 1, f'{height:.2f}%', ha='center', va='bottom')
plt.show()
