import torch
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from training.train import train_model
from training.evaluate import load_and_evaluate


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_path', type=str, default='data/Patient_data.h5')
    parser.add_argument('--save_dir', type=str, default='results/models')
    parser.add_argument('--n_feat', type=int, default=10)
    parser.add_argument('--n_hid', type=int, default=64)
    parser.add_argument('--n_class', type=int, default=2)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--k_max', type=int, default=2)
    parser.add_argument('--alpha', type=float, default=0.15)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval', 'both'])
    parser.add_argument('--model_path', type=str, default='results/models/best_model.pth')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    if args.mode == 'train' or args.mode == 'both':
        print('=' * 80)
        print('Training DiGCN Model')
        print('=' * 80)

        train_model(
            data_path=args.data_path,
            save_dir=args.save_dir,
            n_feat=args.n_feat,
            n_hid=args.n_hid,
            n_class=args.n_class,
            n_layers=args.n_layers,
            k_max=args.k_max,
            alpha=args.alpha,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            device=str(device),
        )

        # update model_path to the best checkpoint saved in this training run
        args.model_path = os.path.join(args.save_dir, 'best_model.pth')

    if args.mode == 'eval' or args.mode == 'both':
        print('\n' + '=' * 80)
        print('Evaluating DiGCN Model')
        print('=' * 80)

        load_and_evaluate(
            model_path=args.model_path,
            data_path=args.data_path,
            n_feat=args.n_feat,
            n_hid=args.n_hid,
            n_class=args.n_class,
            n_layers=args.n_layers,
            k_max=args.k_max,
            alpha=args.alpha,
            dropout=args.dropout,
            batch_size=args.batch_size,
            device=str(device),
        )


if __name__ == '__main__':
    main()