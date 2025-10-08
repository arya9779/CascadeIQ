import torch.nn as nn

# --- LSTM Model Definition ---
# This class is defined in a separate file so it can be imported by
# both the training script and the FastAPI application.

class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Add a sequence dimension of 1
        if len(x.shape) == 2:
            x = x.unsqueeze(1)

        h_lstm, _ = self.lstm(x)
        # Get the last hidden state
        last_hidden_state = h_lstm[:, -1, :]
        out = self.fc(last_hidden_state)
        return out