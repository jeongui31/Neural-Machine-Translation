import os
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from parser import get_parser

class NMTDataset(Dataset):
    def __init__(self, option, mode, src_vocab = None, trg_vocab = None):
        super().__init__()

        assert mode in ['train', 'valid', 'test']
        
        if mode != 'train':
            assert src_vocab is not None
            assert trg_vocab is not None
        
        self.SOS_TOKEN = '<SOS>'
        self.EOS_TOKEN = '<EOS>'
        self.UNK_TOKEN = '<UNK>'
        self.PAD_TOKEN = '<PAD>'

        if mode == 'train':
            src_path = os.path.join(option.sources_path, option.train_src)
            trg_path = os.path.join(option.targets_path, option.train_tgt)
        elif mode == 'valid':
            src_path = os.path.join(option.sources_path, option.valid_src)
            trg_path = os.path.join(option.targets_path, option.valid_tgt)
        elif mode == 'test':
            src_path = os.path.join(option.sources_path, option.test_src)
            trg_path = os.path.join(option.targets_path, option.test_tgt)

        all_data = self.read_data(src_path, trg_path)
        src_sent = [data[0] for data in all_data]
        trg_sent = [data[1] for data in all_data]

        max_seq_len = getattr(option, "max_seq_len", 50)
        filtered_src_sent = [] 
        filtered_trg_sent = []

        for s, t in zip(src_sent, trg_sent):
            if len(s.split()) <= max_seq_len and len(t.split()) <= max_seq_len:
                filtered_src_sent.append(s)
                filtered_trg_sent.append(t)
        src_sent = filtered_src_sent
        trg_sent = filtered_trg_sent

        src_word = [s.split() for s in src_sent]
        trg_word = [t.split() for t in trg_sent]

        if mode == 'train':
            self.src_vocab = self.build_vocab(src_word, option.vocab_size)
            self.trg_vocab = self.build_vocab(trg_word, option.vocab_size)
        else:
            self.src_vocab = src_vocab
            self.trg_vocab = trg_vocab
        src_id = [self.encode(word, self.src_vocab) for word in src_word]
        trg_id = [self.encode(word, self.trg_vocab) for word in trg_word]

        if option.reverse :
            print("[loader] reverse enabled")
            src_id = [self.reverse_ids(ids) for ids in src_id]
        
        self.datas = self.aggregate(src_id, trg_id)

    def read_data(self, src_path, trg_path):
        data = []
        with open(src_path, 'r', encoding='utf-8') as src_f, \
            open(trg_path, 'r', encoding='utf-8') as trg_f:
            for s, t in zip(src_f, trg_f):
                s = s.strip()
                t = t.strip()
                data.append((s, t))
        return data


    def build_vocab(self, data, vocab_size):
        counter = {}
        for sent in data:
            for word in sent:
                counter[word] = counter.get(word, 0) + 1
        word_dict = {word: count for word, count in counter.items()}
        word_list = sorted(word_dict.items(), key = lambda x: x[1], reverse = True)[:vocab_size - 4] #특수토큰 4개

        words = [word for word, count in word_list]
        words.insert(0, self.SOS_TOKEN)
        words.insert(0, self.EOS_TOKEN)
        words.insert(0, self.UNK_TOKEN)
        words.insert(0, self.PAD_TOKEN)

        vocab = {}
        vocab['id2word'] = {idx: word for idx, word in enumerate(words)}
        vocab['word2id'] = {word: idx for idx, word in enumerate(words)}
        vocab['special'] = {
            'SOS_TOKEN': self.SOS_TOKEN,
            'EOS_TOKEN': self.EOS_TOKEN,
            'UNK_TOKEN': self.UNK_TOKEN,
            'PAD_TOKEN': self.PAD_TOKEN
        }
        return vocab

    def encode(self, tokens, vocab):
        tokens = [self.SOS_TOKEN] + tokens + [self.EOS_TOKEN]
        tokens = [vocab['word2id'].get(token) if vocab['word2id'].get(token) else vocab['word2id'].get(self.UNK_TOKEN) for token in tokens]
        return tokens

    # 데이터로더 효율적 학습 위해 src/trg 묶고 길이 기준 정렬
    def aggregate(self, src_id, trg_id):
        src_lens = [len(_id) for _id in src_id]
        trg_lens = [len(_id) for _id in trg_id]
        all_data = list(zip(src_id, src_lens, trg_id, trg_lens))
        all_data = sorted(all_data, key = lambda item: item[1], reverse = True)
        return all_data

    def reverse_ids(self, ids):
        if len(ids) <= 2:
            return ids
        inner = ids[1:-1]
        inner = inner[::-1]
        return [ids[0]] + inner + [ids[-1]]

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, index):
        return list(self.datas[index]) + [
            self.src_vocab['word2id'].get(self.PAD_TOKEN),
            self.trg_vocab['word2id'].get(self.PAD_TOKEN)
        ]

    def get_src_vocab(self):
        return self.src_vocab

    def get_trg_vocab(self):
        return self.trg_vocab


#Dataset에서 나온 샘플 리스트(batch)를 받아서 → 패딩된 텐서 배치로 합쳐주는 함수
def collate_fn(batch_data):
    # 1) 각 샘플에서 요소 꺼내기
    src = [data[0] for data in batch_data]
    src_len = [data[1] for data in batch_data]
    trg = [data[2] for data in batch_data]
    trg_len = [data[3] for data in batch_data]

    src_pad_idx = batch_data[0][4]
    trg_pad_idx = batch_data[0][5]

    # 2) 리스트 → 텐서 리스트
    src = [torch.tensor(seq, dtype=torch.long) for seq in src]
    trg = [torch.tensor(seq, dtype=torch.long) for seq in trg]

    # 3) pad_sequence로 배치 텐서 만들기
    src = pad_sequence(src, batch_first=True, padding_value=src_pad_idx)
    trg = pad_sequence(trg, batch_first=True, padding_value=trg_pad_idx)

    # 4) 길이도 텐서로 변환
    src_len = torch.tensor(src_len, dtype=torch.long)
    trg_len = torch.tensor(trg_len, dtype=torch.long)

    return src, src_len, trg, trg_len


def get_loader(option):
    train_dataset = NMTDataset(option, 'train')
    src_vocab = train_dataset.get_src_vocab()
    trg_vocab = train_dataset.get_trg_vocab()
    
    valid_dataset = NMTDataset(option, 'valid', src_vocab, trg_vocab)
    test_dataset  = NMTDataset(option, 'test' , src_vocab, trg_vocab)

    train_loader = DataLoader(train_dataset, batch_size=option.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=8, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=option.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset , batch_size=option.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    
    return src_vocab, trg_vocab, train_loader, valid_loader, test_loader