import time
import math
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from utils import *
from torch import optim
from torch.autograd import Variable
from torch.utils.data import Dataset



class MilletDataset(Dataset):
    def __init__(self, snp, gwas, lit, phen, pedigree):
        self.snp = snp
        self.gwas = gwas
        self.lit = lit
        self.phen = phen
        self.pedigree = pedigree

    def __len__(self):
        return len(self.snp)

    def __getitem__(self, idx):
        return {
            'snp': self.snp[idx],
            'gwas': self.gwas[idx],
            'lit': self.lit[idx],
            'phen': self.phen[idx],
            'pedigree': self.pedigree[idx]
        }


class Template(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg['cuda'] if torch.cuda.is_available() else 'cpu')
        self.verbose = cfg['verbose']
        self.epochs = cfg['epochs']
        self.seed = cfg['seed']
        self.optimizer_name = cfg['optimizer_name']
        self.optimizer_kwargs = cfg['optimizer_kwargs']
        self.checkpoint = cfg['model_checkpoint_path']
        self.batch = cfg['batch']

        self.layer_magnitudes = {}
        self.optimizer = None

    def forward(self, X):
        raise NotImplementedError("e")

    def get_data_dict_from_dataloader(self, data):


        snp = data['snp'].to(self.device)
        gwas = data['gwas'].to(self.device)
        lit = data['lit'].to(self.device)
        phen = data['phen'].to(self.device)
        pedigree = data['pedigree'].to(self.device)


        inputs = {
            'snp': snp,
            'gwas': gwas,
            'lit': lit,
            'pedigree': pedigree
        }

        labels = {'phen': phen}

        return {'inputs': inputs, 'labels': labels}

    def loss(self, output, data_dict):

        criterion = nn.MSELoss()
        y_true = data_dict['labels']['phen']
        y_pred = output['phen_pred']
        loss = criterion(y_pred, y_true)
        return loss, {'mse_loss': loss.item()}

    def analyse_predictions(self, y_true, y_pred, info={}):

        true = y_true['phen'].cpu().detach().numpy()
        pred = y_pred['phen_pred'].cpu().detach().numpy()

        mse = np.mean((true - pred) ** 2)
        mae = np.mean(np.abs(true - pred))
        try:
            pcc = np.corrcoef(true, pred)[0, 1]
        except:
            pcc = 0.0

        metrics = {
            f"{info['phase']}_epoch_loss": info['epoch_loss'],
            'mse': mse,
            'pcc': pcc,
            'mae': mae
        }
        return metrics

    def train_or_eval_dataset(self, dataloaders, dataset_sizes, phase):
        assert phase in ['train', 'test'], print('Wrong phase!')

        if phase == 'train' and self.optimizer is None:
            self.setup_optimizers(self.optimizer_name, self.optimizer_kwargs)

        if phase == 'train':
            self.train(True)
        else:
            self.train(False)

        running_loss = 0.0
        n_batches_loaded = 0
        loss_details = []
        concatenated_labels = {'phen': []}
        concatenated_outputs = {'phen_pred': []}

        for data in dataloaders[phase]:
            n_batches_loaded += 1
            data_dict = self.get_data_dict_from_dataloader(data)
            inputs = data_dict['inputs']
            labels = data_dict['labels']

            if phase == 'train':
                self.optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = self.forward(inputs)

                loss, loss_detail = self.loss(outputs, data_dict)
                loss_details.append(loss_detail)

                concatenated_labels['phen'].append(labels['phen'])
                concatenated_outputs['phen_pred'].append(outputs['phen_pred'])

                if phase == 'train':
                    loss.backward()
                    self.optimizer.step()

            running_loss += loss.item() * labels['phen'].size(0)

        concatenated_labels['phen'] = torch.cat(concatenated_labels['phen'], dim=0)
        concatenated_outputs['phen_pred'] = torch.cat(concatenated_outputs['phen_pred'], dim=0)

        epoch_loss = running_loss / dataset_sizes[phase]
        info = {
            'phase': phase,
            'dataset_size': dataset_sizes[phase],
            'epoch_loss': epoch_loss,
            'loss_details': loss_details
        }
        metrics_for_epoch = self.analyse_predictions(concatenated_labels, concatenated_outputs, info)
        if self.verbose['metrics']:
            print(metrics_for_epoch)

        return metrics_for_epoch

    def fit(self, dataloaders, dataset_sizes):
        since = time.time()
        all_metrics = {}

        for epoch in range(self.epochs):
            epoch_t0 = time.time()
            print('\nEpoch {}/{}'.format(epoch, self.epochs - 1))
            print('-' * 60)
            metrics_for_epoch = {}

            metrics_for_phase = self.train_or_eval_dataset(dataloaders, dataset_sizes, 'train')
            metrics_for_epoch.update(metrics_for_phase)

            all_metrics[epoch] = metrics_for_epoch
            print('Total second taken for epoch: %2.3fs' % (time.time() - epoch_t0))

            if self.verbose['layer_magnitudes']:
                print('\n\n Printing layer magnitudes')
                self.print_layer_magnitudes(epoch)

        torch.save(self.state_dict(), self.checkpoint)
        all_metrics['final_results'] = metrics_for_epoch
        time_elapse = time.time() - since
        all_metrics['total_seconds_to_train'] = time_elapse
        print("Training complete in {:.0f}m, {:.0f}s".format(time_elapse // 60, time_elapse % 60))

        self.load_state_dict(torch.load(self.checkpoint))
        self.eval()  # 标准的评估模式
        print('The test set metrics: ')
        test_metrics = self.train_or_eval_dataset(dataloaders, dataset_sizes, 'test')
        return test_metrics

    def setup_optimizers(self, optimizer_name, optimizer_kwargs):

        params = list(filter(lambda p: p.requires_grad, self.parameters()))
        if len(params) == 0:
            raise ValueError("q")

        if optimizer_name == 'sgd':
            self.optimizer = optim.SGD(params, **optimizer_kwargs)
        elif optimizer_name == 'adam':
            self.optimizer = optim.Adam(params, **optimizer_kwargs)
        else:
            raise Exception('Not a valid optimizer (sgd/adam)')

    def print_layer_magnitudes(self, epoch):
        for name, param in self.named_parameters():
            magnitude = np.linalg.norm(param.data.cpu().numpy())
            if name not in self.layer_magnitudes:
                self.layer_magnitudes[name] = magnitude
                print('The magnitude of layer %s at epoch %i is %2.5f' % (name, epoch, magnitude))
            else:
                old_magnitude = self.layer_magnitudes[name]
                delta_magnitude = magnitude - old_magnitude
                print(
                    'The magnitude of layer %s at epoch %i is %2.5f (delta %2.5f from last epoch)' % (
                        name, epoch, magnitude, delta_magnitude
                    )
                )
                self.layer_magnitudes[name] = magnitude