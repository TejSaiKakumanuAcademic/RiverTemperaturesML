"""
rivertemp.core.network

Author: Tej Sai Kakumanu
Affiliation: University of Massachusetts Dartmouth
Date: 2026-06-02

Description:
This script defines the neural network architectures used for predicting river 
water temperatures. It includes the standard multi-layer perceptron (Net24) and 
parameter-tuning architectures (NetTune) written in PyTorch. These networks are 
designed to accept physical forcings and return sequential 24-hour predictions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')

def np_to_th(x):
    n_samples = len(x)
    return torch.from_numpy(x).to(torch.float).to(DEVICE).reshape(n_samples, -1)

class Net4(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        n_unitsI=36,
        h1_units=24,
        h2_units=12,
        h3_units=6,
        epochs=1000,
        loss=nn.MSELoss(),
        lr=1e-3,
        loss2=None,
        loss2_weight=0.1,
    ) -> None:
        super().__init__()

        self.epochs = epochs
        self.loss = loss
        self.loss2 = loss2
        self.loss2_weight = loss2_weight
        self.lr = lr
        self.n_unitsI = n_unitsI
        self.h1_units = h1_units
        self.h2_units = h2_units
        self.h3_units = h3_units

        self.layers = nn.Sequential(
            nn.Linear(input_dim, self.n_unitsI),
            nn.ReLU(),
            nn.Linear(self.n_unitsI, self.h1_units),
            nn.ReLU(),
            nn.Linear(self.h1_units, self.h2_units),
            nn.ReLU(),
            nn.Linear(self.h2_units, self.h3_units),
            nn.ReLU(),
        )
        self.out = nn.Linear(self.h3_units, output_dim)

    def forward(self, x):
        h = self.layers(x)
        out = self.out(h)
        return out

    def fit(self, X, y):
        Xt = np_to_th(X)
        yt = np_to_th(y)
        
        optimiser = optim.Adam(self.parameters(), lr=self.lr)
        self.train()
        losses = []
        for ep in range(self.epochs):
            optimiser.zero_grad()
            outputs = self.forward(Xt)
            loss = self.loss(yt, outputs)
            if self.loss2:
                loss += self.loss2_weight * self.loss2(self, Xt)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())

            log_interval = max(1, int(self.epochs / 10))
            if ep % log_interval == 0:
                print(f"Epoch {ep}/{self.epochs}, loss: {losses[-1]:.7f}")
        return losses

    def predict(self, X):
        self.eval()
        out = self.forward(np_to_th(X))
        return out.detach().cpu().numpy()

    def predict_with_grad(self, X):
        self.eval()
        out = self.forward(np_to_th(X))
        return out

    def predict_sequence(self, X, initial_value, feature_index=-1):
        """
        Sequentially predict across dataset X using dynamic updating of a specified feature.
        Args:
            X: numpy array of shape (N, input_dim)
            initial_value: float, initial value to use for the feature
            feature_index: int, index of the feature to update (default is last feature)

        Returns:
            numpy array of predicted outputs
        """
        self.eval()
        if isinstance(X, torch.Tensor):
            X_seq = X.clone().detach().to(torch.float).to(DEVICE)
        else:
            X_seq = torch.from_numpy(X.copy()).to(torch.float).to(DEVICE)

        preds = []
        current_value = torch.tensor(initial_value, dtype=torch.float, device=DEVICE).reshape(1, 1)

        for i in range(X_seq.shape[0]):
            X_step = X_seq[i].clone().unsqueeze(0)
            X_step[0, feature_index] = current_value
            pred = self.forward(X_step)
            preds.append(pred.detach().cpu().numpy().flatten())
            current_value = pred.view(1, 1)

        return np.vstack(preds)


class NetDisc2(Net4):
    """
    Improved Parameter Tuning Network.
    Passes training data to the physics loss function to ensure parameters
    are tuned on satisfying physics for REAL inputs, not random noise.
    """
    def __init__(
        self,
        input_dim,
        output_dim,
        n_unitsI=36,
        h1_units=24,
        h2_units=12,
        h3_units=6,
        epochs=1000,
        loss=nn.MSELoss(),
        lr=0.001,
        loss2=None,
        loss2_weight=0.1,
    ) -> None:
        super().__init__(
            input_dim, output_dim, n_unitsI, h1_units, h2_units, h3_units, epochs, loss, lr, loss2, loss2_weight
        )

        self.a1 = nn.Parameter(torch.tensor(35.0))
        self.a2 = nn.Parameter(torch.tensor(4.2))
        self.a3 = nn.Parameter(torch.tensor(37.0))
        self.a4 = nn.Parameter(torch.tensor(4.6))
        
        self.b1 = nn.Parameter(torch.tensor(105.0))
        self.b2 = nn.Parameter(torch.tensor(23.0))
        self.b3 = nn.Parameter(torch.tensor(-73.0))
        self.b4 = nn.Parameter(torch.tensor(9.1))

    def fit(self, X, y):
        Xt = np_to_th(X)
        yt = np_to_th(y)

        optimiser = optim.Adam(self.parameters(), lr=self.lr)
        self.train()
        losses = []
        for ep in range(self.epochs):
            optimiser.zero_grad()
            outputs = self.forward(Xt)
            loss = self.loss(yt, outputs)
            if self.loss2:
                # CRITICAL: Pass Xt (real data) to physics loss
                loss += self.loss2_weight * self.loss2(self, Xt)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())

            log_interval = max(1, int(self.epochs / 10))
            if ep % log_interval == 0:
                print(f"Epoch {ep}/{self.epochs}, loss: {losses[-1]:.7f}")
        return losses

class Net24(nn.Module):
    """
    A neural network designed for predicting 24 hours of river temperature.
    Input: (N_forcing_vars * 24) + 1 (initial temp).
    Output: 24 hourly temperature predictions.
    """
    def __init__(
        self,
        input_dim,
        output_dim=24,
        n_unitsI=512,
        h1_units=256,
        h2_units=128,
        h3_units=64,
        epochs=1000,
        loss=nn.MSELoss(),
        lr=1e-3,
        loss2=None,
        loss2_weight=0.1
    ) -> None:
        super().__init__()

        self.epochs = epochs
        self.loss = loss
        self.loss2 = loss2
        self.loss2_weight = loss2_weight
        self.lr = lr
        self.n_unitsI = n_unitsI
        self.h1_units = h1_units
        self.h2_units = h2_units
        self.h3_units = h3_units
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, self.n_unitsI),
            nn.ReLU(),
            nn.Linear(self.n_unitsI, self.h1_units),
            nn.ReLU(),
            nn.Linear(self.h1_units, self.h2_units),
            nn.ReLU(),
            nn.Linear(self.h2_units, self.h3_units),
            nn.ReLU()
        )
        self.out = nn.Linear(self.h3_units, output_dim)

    def forward(self, x):
        """Defines the forward pass of the network."""
        h = self.layers(x)
        out = self.out(h)
        return out

    def fit(self, X, y):
        """Trains the neural network."""
        Xt = np_to_th(X)
        yt = np_to_th(y)
        
        optimiser = optim.Adam(self.parameters(), lr=self.lr)
        self.train() 
        losses = []
        
        for ep in range(self.epochs):
            optimiser.zero_grad()
            outputs = self.forward(Xt)
            loss = self.loss(yt, outputs)
            if self.loss2:
                loss += self.loss2_weight * self.loss2(self, Xt) 
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
            
            log_interval = max(1, int(self.epochs / 10))
            if ep % log_interval == 0:
                print(f"Epoch {ep}/{self.epochs}, loss: {losses[-1]:.7f}")
                
        return losses

    def predict(self, X):
        self.eval() 
        out = self.forward(np_to_th(X))
        return out.detach().cpu().numpy()

class Net24_v2(nn.Module):
    """
    A neural network designed for predicting 24 hours of river temperature.
    Input: (N_forcing_vars * 24) + 1 (initial temp).
    Output: 24 hourly temperature predictions.
    """
    def __init__(
        self,
        input_dim,
        output_dim=24,
        n_unitsI=256,
        h1_units=128,
        h2_units=64,
        h3_units=32,
        epochs=1000,
        loss=nn.MSELoss(),
        lr=1e-3,
        loss2=None,
        loss2_weight=0.1
    ) -> None:
        super().__init__()

        self.epochs = epochs
        self.loss = loss
        self.loss2 = loss2
        self.loss2_weight = loss2_weight
        self.lr = lr
        self.n_unitsI = n_unitsI
        self.h1_units = h1_units
        self.h2_units = h2_units
        self.h3_units = h3_units
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, self.n_unitsI),
            nn.ReLU(),
            nn.Linear(self.n_unitsI, self.h1_units),
            nn.ReLU(),
            nn.Linear(self.h1_units, self.h2_units),
            nn.ReLU(),
            nn.Linear(self.h2_units, self.h3_units),
            nn.ReLU()
        )
        self.out = nn.Linear(self.h3_units, output_dim)

    def forward(self, x):
        """Defines the forward pass of the network."""
        h = self.layers(x)
        out = self.out(h)
        return out

    def fit(self, X, y):
        """Trains the neural network."""
        Xt = np_to_th(X)
        yt = np_to_th(y)
        
        optimiser = optim.Adam(self.parameters(), lr=self.lr)
        self.train() 
        losses = []
        
        for ep in range(self.epochs):
            optimiser.zero_grad()
            outputs = self.forward(Xt)
            loss = self.loss(yt, outputs)
            if self.loss2:
                loss += self.loss2_weight * self.loss2(self, Xt) 
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
            
            log_interval = max(1, int(self.epochs / 10))
            if ep % log_interval == 0:
                print(f"Epoch {ep}/{self.epochs}, loss: {losses[-1]:.7f}")
                
        return losses

    def predict(self, X):
        self.eval() 
        out = self.forward(np_to_th(X))
        return out.detach().cpu().numpy()

class NetTune(Net24):
    """
    A subclass of Net24 that includes trainable parameters for physical coefficients.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.a1 = nn.Parameter(torch.tensor(35.0))
        self.a2 = nn.Parameter(torch.tensor(4.2))
        self.a3 = nn.Parameter(torch.tensor(37.0))
        self.a4 = nn.Parameter(torch.tensor(4.6))
        
        self.b1 = nn.Parameter(torch.tensor(105.0))
        self.b2 = nn.Parameter(torch.tensor(23.0))
        self.b3 = nn.Parameter(torch.tensor(-73.0))
        self.b4 = nn.Parameter(torch.tensor(9.1))
