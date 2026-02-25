# utils/logger.py

import os
import time


class Logger:
    def __init__(self, log_dir, log_file='training.log'):
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, log_file)

        with open(self.log_path, 'w') as f:
            f.write('=' * 80 + '\n')
            f.write('DiGCN Training Log\n')
            f.write(f'Started at: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
            f.write('=' * 80 + '\n\n')

    def log(self, message):
        print(message)
        with open(self.log_path, 'a') as f:
            f.write(message + '\n')

    def log_epoch(self, epoch, max_epochs, train_loss, train_acc, val_loss, val_acc):
        message = f'Epoch {epoch + 1}/{max_epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}'
        self.log(message)

    def log_best(self, epoch, val_acc):
        message = f'New best model at epoch {epoch + 1} with validation accuracy: {val_acc:.4f}'
        self.log(message)

    def log_early_stop(self, epoch):
        message = f'Early stopping at epoch {epoch + 1}'
        self.log(message)

    def log_final_results(self, best_epoch, best_val_acc, test_acc):
        self.log('\n' + '=' * 80)
        self.log('Training Completed')
        self.log('=' * 80)
        self.log(f'Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch + 1}')
        self.log(f'Test accuracy: {test_acc:.4f}')
        self.log('=' * 80 + '\n')

    def log_evaluation(self, accuracy, precision, recall, f1, auc, cm):
        self.log('=' * 80)
        self.log('Evaluation Results')
        self.log('=' * 80)
        self.log(f'Accuracy:  {accuracy:.4f}')
        self.log(f'Precision: {precision:.4f}')
        self.log(f'Recall:    {recall:.4f}')
        self.log(f'F1-Score:  {f1:.4f}')
        self.log(f'AUC:       {auc:.4f}')
        self.log('=' * 80)
        self.log('Confusion Matrix:')
        self.log(str(cm))
        self.log('=' * 80)