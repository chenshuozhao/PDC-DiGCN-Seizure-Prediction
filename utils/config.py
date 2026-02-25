# utils/config.py

class Config:
    def __init__(self):
        self.data_path = 'data/Patient_data.h5'
        self.save_dir = 'results/models'
        self.log_dir = 'results/logs'

        self.n_feat = 10
        self.n_hid = 64
        self.n_class = 2
        self.n_layers = 3
        self.k_max = 2

        self.alpha = 0.15
        self.dropout = 0.5

        self.lr = 0.01
        self.weight_decay = 5e-4

        self.max_epochs = 100
        self.patience = 20
        self.batch_size = 32

        self.train_ratio = 0.6
        self.val_ratio = 0.2
        self.test_ratio = 0.2

        self.seed = 42

        self.device = 'cuda'


def get_config():
    return Config()