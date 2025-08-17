import random, sys, os, json
import os
import sys
import time
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, accuracy_score
from scipy.stats import pearsonr
import pandas as pd
DUMMY = 22
#from data_util import get_data_set, unscale

 
import torch.nn as nn
import torch.nn.functional as F
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
torch.backends.cudnn.deterministic = True

def scale(x, minval, maxval):
    return (x - minval) / (maxval - minval + 1e-8)


class PeptideDataset(torch.utils.data.Dataset):
    def __init__(self, sequences, meta_data, labels, lens, tasks):
        self.sequences = sequences
        self.meta_data = meta_data
        self.labels = labels
        self.lens = lens
        self.tasks = tasks

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (self.sequences[idx],
                self.meta_data[idx],
                self.labels[idx],
                self.lens[idx],
                self.tasks[idx])

def int_dataset(dat, timesteps, num_input, middle = True):
    oh_dat = (np.ones([len(dat), timesteps, 1], dtype=np.int32)*DUMMY).astype(np.int32)

    cnt = 0
    for c, row in dat.iterrows():
        ie = np.array(row['encseq'])
        oe = ie.reshape(len(ie), 1)
        if middle:
            oh_dat[cnt, ((60-oe.shape[0])//2): ((60-oe.shape[0])//2)+oe.shape[0], :] = oe
        else:
            oh_dat[cnt, 0:oe.shape[0], :] = oe
        cnt += 1

    return oh_dat
def get_data_set(model_params, return_array=False, middle=False):
    do_one_hot = False
    reverse = False
    intrinsic_test = model_params['train_file'] == model_params['test_file']

    sname = 'Modified_sequence'
    data = pd.read_pickle(model_params['train_file']).sample(frac=1).reset_index(drop=True)

    if not intrinsic_test:
        data_test = pd.read_pickle(model_params['test_file'])
        test_from = len(data)
        data = pd.concat([data, data_test], ignore_index=True, sort=False)

    if model_params['num_classes'] == 1:
        lab = data[model_params['lab_name']].values
        min_lab = data['minval']
        max_lab = data['maxval']
        lab = scale(lab, min_lab, max_lab).values

        scaling_dict = {}
        for i in range(max(model_params['num_tasks'], 1)):
            a = data[data['task'] == i]['minval'].values[0]
            b = data[data['task'] == i]['maxval'].values[0]
            scaling_dict[str(i)] = (float(a), float(b))
        model_params['scaling_dict'] = scaling_dict
    else:
        lab = data[model_params['lab_name']].values

    dat = data[sname].values
    frame = [
        data['Charge'].values if model_params['num_classes'] == 1 and 'Charge' in data.columns else np.zeros_like(lab)]

    if intrinsic_test:
        seqs = list(sorted(set(dat)))
        np.random.shuffle(seqs)
        idx = int(0.9 * len(seqs))
        training_seqs, test_seqs = seqs[:idx], seqs[idx:]
        dd = pd.DataFrame({'seqs': dat})
        training_idx = dd[dd['seqs'].isin(training_seqs)].index.astype(int)
        test_idx = dd[dd['seqs'].isin(test_seqs)].index.astype(int)
    else:
        training_idx = data[:test_from].index.astype(int)
        test_idx = data[test_from:].index.astype(int)

    if model_params['reduce_train'] != 1.0:
        training_idx = training_idx[:int(len(training_idx) * model_params['reduce_train'])]

    frame = [f.reshape(-1, 1) for f in frame]
    meta_data = np.concatenate(frame, axis=1)
    lab = np.reshape(lab, [lab.shape[0], 1])

    data['lens'] = data['Modified_sequence'].str.len()
    dtest = data.iloc[test_idx]
    dtrain = data.iloc[training_idx]

    one_dat = int_dataset(data, model_params['timesteps'], model_params['num_input'], middle=False)
    if reverse:
        for i, row in enumerate(one_dat):
            no_dum = row[row != DUMMY]
            no_dum_flip = np.flip(no_dum, 0)
            one_dat[i, :len(no_dum)] = no_dum_flip[:, np.newaxis]

    x_train = torch.tensor(one_dat[training_idx], dtype=torch.long)
    y_train = torch.tensor(lab[training_idx], dtype=torch.float32)
    m_train = torch.tensor(meta_data[training_idx], dtype=torch.float32)
    l_train = torch.tensor(dtrain['lens'].values, dtype=torch.long)
    t_train = torch.tensor(dtrain['task'].values, dtype=torch.long)

    x_test = torch.tensor(one_dat[test_idx], dtype=torch.long)
    y_test = torch.tensor(lab[test_idx], dtype=torch.float32)
    m_test = torch.tensor(meta_data[test_idx], dtype=torch.float32)
    l_test = torch.tensor(dtest['lens'].values, dtype=torch.long)
    t_test = torch.tensor(dtest['task'].values, dtype=torch.long)

    train_dataset = PeptideDataset(x_train, m_train, y_train, l_train, t_train)
    test_dataset = PeptideDataset(x_test, m_test, y_test, l_test, t_test)

    print('done generating data trainsize:', len(train_dataset), 'testsize', len(test_dataset))

    return train_dataset, test_dataset, len(train_dataset), len(test_dataset), meta_data

def ensure_dir(file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)

class SimpleAttention(nn.Module):
    def __init__(self, units):
        super(SimpleAttention, self).__init__()
        self.W = nn.Linear(units, units, bias=False)
        self.v = nn.Linear(units, 1, bias=False)

    def forward(self, x):
        # x: [batch, seq_len, units]
        u = torch.tanh(self.W(x))  # [batch, seq_len, units]
        scores = self.v(u)          # [batch, seq_len, 1]
        weights = torch.softmax(scores, dim=1)  # [batch, seq_len, 1]
        output = (weights * x).sum(dim=1)       # [batch, units]
        return output

def get_final_hidden(hidden_state):
    # hidden_state shape: [batch, hidden_size]
    # TensorFlow代码里你用的是 final_fw.h ，这里hidden已经是h
    # 所以直接返回
    return hidden_state

class BiRNN_new(nn.Module):
    def __init__(self, dict_size=32, num_hidden=128, num_layers=1, num_classes=1,
                 use_embedding=True, sequence_length=66, meta_data_dim=0):
        super(BiRNN_new, self).__init__()
        self.use_embedding = use_embedding
        self.num_hidden = num_hidden
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.meta_data_dim = meta_data_dim

        if use_embedding:
            self.embedding = nn.Embedding(dict_size, num_hidden)
        else:
            self.embedding = None

        self.lstm = nn.LSTM(input_size=128 ,
                            hidden_size=num_hidden,
                            num_layers=num_layers,
                            batch_first=True,
                            bidirectional=True)

        # 用于残差连接的投影层（input维度与输出维度一致）
        self.proj = nn.Linear(num_hidden, 2 * num_hidden)

        self.attention = SimpleAttention(2 * num_hidden)

        # 全连接层
        # 拼接注意力池化，LSTM最后隐藏状态拼接和meta_data
        self.fc1 = nn.Linear(2 * num_hidden + 2 * num_hidden + meta_data_dim, num_hidden)
        self.fc2 = nn.Linear(num_hidden, num_classes)

    def forward(self, x, c=None):
        # x shape: [batch, seq_len] or [batch, seq_len, feature]
        # c shape: [batch, meta_data_dim]
        # l shape: sequence lengths (optional, currently unused)

        x = x.squeeze(-1)  # 去掉最后一维
        if self.use_embedding:
            x = self.embedding(x)


        # LSTM输出
        rnn_out, (hn, cn) = self.lstm(x)  # rnn_out: [batch, seq_len, 2*num_hidden]

        # 残差连接: 先对输入x进行投影(需要维度匹配)
        # 注意输入x维度可能是 num_hidden 或 1，这里先投影到2*num_hidden
        # 先对输入维度做个线性变换投影
        x_proj = self.proj(x if x.shape[-1] == self.num_hidden else x.expand(-1, -1, self.num_hidden))
        # rnn_out和x_proj求和
        rnn_out = rnn_out + x_proj  # [batch, seq_len, 2*num_hidden]

        # 注意力池化
        attention = self.attention(rnn_out)  # [batch, 2*num_hidden]

        # LSTM最后一层前向和后向隐藏状态拼接
        # hn shape: (num_layers*2, batch, hidden_size)
        # 取最后一层
        final_fw_h = hn[-2]  # [batch, hidden_size]
        final_bw_h = hn[-1]  # [batch, hidden_size]

        final_concat = torch.cat([final_fw_h, final_bw_h], dim=1)  # [batch, 2*num_hidden]

        # 拼接attention池化 + final hidden + c
        if c is None:
            c = torch.zeros((x.shape[0], self.meta_data_dim), device=x.device)
        feat = torch.cat([attention, final_concat, c], dim=1)  # [batch, 2*num_hidden + 2*num_hidden + meta_data_dim]

        l1 = F.relu(self.fc1(feat))
        preds = self.fc2(l1)  # [batch, num_classes]

        return preds, l1, None, None, None, None

def train_loop(model, dataloader, optimizer, criterion, device, meta_data_shape, use_uncertainty=False, num_tasks=-1):
    model.train()
    running_loss = 0.
    for batch_x, batch_c, batch_y, batch_l, batch_t in dataloader:
        batch_x = batch_x.to(device)
        batch_c = batch_c.to(device)
        batch_y = batch_y.to(device)
        batch_l = batch_l.to(device)
        if num_tasks != -1:
            batch_t = batch_t.to(device)
        
        optimizer.zero_grad()
        # 假设你的模型接口是类似：output = model(batch_x, batch_c, batch_l, batch_t)
        if num_tasks == -1:
            prediction, cert = model(batch_x, batch_c)


        else:
            #prediction, cert = model(batch_x, batch_c, batch_l, batch_t)
            prediction, cert = model(batch_x, batch_c)

        if use_uncertainty:
            # 示例loss，和tensorflow中的 loss_op对应
            loss = torch.mean(0.5 * torch.pow(prediction - batch_y, 2) * torch.exp(-cert) + 0.5 * cert)
        else:
            if num_tasks == -1:
                loss = criterion(prediction, batch_y)
            else:
                # multitask的loss示例
                # prediction是列表或tensor，batch_t指示任务索引，取对应预测值计算loss
                # 这里给出伪代码
                pp = torch.stack(prediction, dim=1)  # 假设prediction是list
                ppp = torch.sum(pp * torch.nn.functional.one_hot(batch_t, num_classes=num_tasks).float(), dim=1)
                ppp = ppp.view(-1, 1)
                loss = criterion(ppp, batch_y)

        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    return running_loss / len(dataloader)


def evaluate(model, dataloader, device, meta_data_shape, use_uncertainty=False, num_tasks=-1, num_classes=1):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch_x, batch_c, batch_y, batch_l, batch_t in dataloader:
            batch_x = batch_x.to(device)
            batch_c = batch_c.to(device)
            batch_y = batch_y.to(device)
            batch_l = batch_l.to(device)
            if num_tasks != -1:
                batch_t = batch_t.to(device)

            if num_tasks == -1:
                #prediction, _ = model(batch_x, batch_c, batch_l)
                prediction, _ = model(batch_x, batch_c)

            else:
                #prediction, _ = model(batch_x, batch_c, batch_l, batch_t)
                prediction, _ = model(batch_x, batch_c)

            if num_tasks != -1:
                pp = torch.stack(prediction, dim=1)
                prediction = torch.gather(pp, 1, batch_t.unsqueeze(1)).squeeze(1)
            all_preds.append(prediction.cpu().numpy())
            all_labels.append(batch_y.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    if num_classes == 1:
        pearson = pearsonr(preds, labels)[0]
        r2 = r2_score(labels, preds)
        rel = np.abs((labels - preds) / labels) * 100
        metrics = {
            'pearson': pearson,
            'r2': r2,
            'mean_abs_rel_error': np.mean(rel)
        }
    else:
        acc = accuracy_score(np.argmax(preds, axis=1), labels)
        metrics = {'accuracy': acc}

    return metrics, preds, labels


def main():
     
    bt = 512
    m_dir = sys.argv[1]  # model dir
    train_data = sys.argv[2]
    test_data = sys.argv[3]

    SAVE_INTERVAL = 10000
    EVAL_interval = 5000
    display_step = 200

    ensure_dir(m_dir)

    model_params = {
        'lab_name': 'label',
        'num_input': 64,
        'timesteps': 66,
        'num_hidden': 128,
        'num_layers': 2,
        'num_classes': 1,
        'dropout_keep_prob': 0.9,
        'use_uncertainty': False,
        'use_attention': True,
        'simple': False,
        'num_tasks': -1,
        'batch_size': bt,
        'model_dir': m_dir,
        'lr_base': 0.001,
        'training_steps': 55000,
        'reduce_lr_step': 50000,
    }

 
    figure_dir = model_params['model_dir'] + 'figures/'
    ensure_dir(figure_dir)
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    device = torch.device("cpu")

    #model = BiRNN_new(model_params).to(device)
 

    model_params['train_file'] = train_data   
    model_params['test_file'] = test_data  
    model_params['reduce_train'] = 0.5

    #dataset_train, dataset_test, meta_data = get_data_set(model_params)
    dataset_train, dataset_test, train_size, test_size, meta_data = get_data_set(model_params)

    with open(model_params['model_dir'] + 'model_params.json', 'w') as f:
         json.dump(model_params, f)

    train_loader = DataLoader(dataset_train, batch_size=model_params['batch_size'], shuffle=True,num_workers=4,pin_memory=True  )
    test_loader = DataLoader(dataset_test, batch_size=model_params['batch_size'], shuffle=False,num_workers=4,pin_memory=True )


    model = BiRNN_new(
    dict_size=32,
    num_hidden=model_params['num_hidden'],
    num_layers=model_params['num_layers'],
    num_classes=model_params['num_classes'],
    use_embedding=True,
    sequence_length=model_params['timesteps'],
    meta_data_dim=meta_data.shape[1])

    optimizer = torch.optim.Adam(model.parameters(), lr=model_params['lr_base'])
    criterion = torch.nn.MSELoss() if model_params['num_classes'] == 1 else torch.nn.CrossEntropyLoss()

    model = model.to(device)
    model.train()

    start_step = 0

    loss_fn = torch.nn.MSELoss()

    for step in range(start_step, model_params['training_steps'] + 1):

        if step <= model_params['reduce_lr_step']:
            lr = model_params['lr_base']
        else:
            lr = model_params['lr_base'] / 10.
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('ok!!!!!!!!!........................................', step)

        model.train()
        for batch_x, batch_c, batch_y, batch_l, batch_t in train_loader:
            batch_x = batch_x.to(device)
            batch_c = batch_c.to(device)
            batch_y = batch_y.to(device).view(-1, 1)
            #batch_l = batch_l.to(device)
            batch_t = batch_t.to(device) if model_params['num_tasks'] != -1 else None

            optimizer.zero_grad()


            #outputs = model(batch_x, batch_c)  # forward pass
            outputs, l1, *_ = model(batch_x, batch_c)
            if model_params['num_tasks'] != -1:
                outputs = outputs[range(outputs.size(0)), batch_t.view(-1)]
                outputs = outputs.view(-1, 1)

            loss = loss_fn(outputs, batch_y)
            loss.backward()
            optimizer.step()

        if step % display_step == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                for batch_x, batch_c, batch_y, batch_l, batch_t in train_loader:
                    batch_x = batch_x.to(device)
                    batch_c = batch_c.to(device)
                    batch_y = batch_y.to(device).view(-1, 1)
                    batch_l = batch_l.to(device)
                    batch_t = batch_t.to(device) if model_params['num_tasks'] != -1 else None

                    outputs, l1, *_ = model(batch_x, batch_c)
                    if model_params['num_tasks'] != -1:
                        outputs = outputs[range(outputs.size(0)), batch_t.view(-1)]
                        outputs = outputs.view(-1, 1)
                
                    loss = loss_fn(outputs, batch_y)
                    pred = outputs.cpu().numpy().squeeze()
                    true = batch_y.cpu().numpy().squeeze()

                    if model_params['num_classes'] == 1:
                        pearson = np.corrcoef(pred, true)[0, 1]
                        r2 = r2_score(true, pred)
                        rel = np.abs((true - pred) / true * 100).mean()
                        print(f"Step {step}, Loss: {loss.item():.4f}, Pearson: {pearson:.4f}, R2: {r2:.4f}, REL: {rel:.2f}%")
                    else:
                        acc = accuracy_score(np.argmax(pred, axis=1), true)
                        print(f"Step {step}, Loss: {loss.item():.4f}, Accuracy: {acc:.4f}")
            model.train()

        if step % EVAL_interval == 0:
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch_x, batch_c, batch_y, batch_l, batch_t in test_loader:
                    batch_x = batch_x.to(device)
                    batch_c = batch_c.to(device)
                    batch_y = batch_y.to(device).view(-1, 1)
                    batch_l = batch_l.to(device)
                    batch_t = batch_t.to(device) if model_params['num_tasks'] != -1 else None

                    #outputs = model(batch_x, batch_c, batch_l)
                    outputs, l1, *_ = model(batch_x, batch_c)

                    if model_params['num_tasks'] != -1:
                        outputs = outputs[range(outputs.size(0)), batch_t.view(-1)]
                        outputs = outputs.view(-1, 1)

                    all_preds.append(outputs.cpu())
                    all_labels.append(batch_y.cpu())

            preds = torch.cat(all_preds).numpy().squeeze()
            labels = torch.cat(all_labels).numpy().squeeze()
        
            if model_params['num_classes'] == 1:
                pearson = np.corrcoef(preds, labels)[0, 1]
                r2 = r2_score(labels, preds)
                rel = np.abs((labels - preds) / labels * 100).mean()
                print(f"[Eval Step {step}] Pearson: {pearson:.4f}, R2: {r2:.4f}, REL: {rel:.2f}%")
            else:
                acc = accuracy_score(np.argmax(preds, axis=1), labels)
                print(f"[Eval Step {step}] Accuracy: {acc:.4f}")

        if step % SAVE_INTERVAL == 0 and step != 0:
            save_path = f"{model_params['model_dir']}/model{step}.pt"
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")





if __name__ == '__main__':
    main()




