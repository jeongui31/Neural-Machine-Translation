import os
import math

import torch
import torch.nn as nn
import torch.optim as optim 

from parser import get_parser
from loader import get_loader
from module import get_module
from misc import (
    train, valid,
    save_best_model, load_best_model,
    save_sample, eval_bleu
)
import torch.backends.cudnn as cudnn
cudnn.benchmark = True

parser = get_parser()
option = parser.parse_args()

root_path = 'results'
os.makedirs(root_path, exist_ok=True)
save_folder = os.path.join(root_path, 'save', option.name) # model pt file
os.makedirs(save_folder, exist_ok=True)
result_folder = os.path.join(root_path, 'result', option.name) # translation file
os.makedirs(result_folder, exist_ok=True)

save_path = os.path.join(save_folder, "best.pt") 

if option.dropout:
    option.dropout_p = 0.2
    option.num_epochs = 12
    option.update_lr_epoch = 8
else:
    option.dropout_p = 0.0
    option.num_epochs = 10
    option.update_lr_epoch = 5

if torch.cuda.is_available():
    torch.cuda.set_device(1)
    device = torch.device('cuda:3')
else:
    device = torch.device('cpu')
print(f"[main] device={device}")


print("\n===== TRAINING SETTINGS =====")
for k, v in vars(option).items():
    print(f"{k}: {v}")
print("================================\n")


src_vocab, trg_vocab, train_loader, valid_loader, test_loader = get_loader(option)
src_vocab_size = len(src_vocab['word2id'])
trg_vocab_size = len(trg_vocab['word2id'])
print(f"[main] src_vocab_size: {src_vocab_size}, trg_vocab_size: {trg_vocab_size}")

src_padded_idx = src_vocab['word2id'].get(src_vocab['special']['PAD_TOKEN'])
trg_padded_idx = trg_vocab['word2id'].get(trg_vocab['special']['PAD_TOKEN'])
print(f"[main] src_padded_idx: {src_padded_idx}, trg_padded_idx: {trg_padded_idx}")

# 디버깅: 첫 배치 문장 한 두 개만 확인
debug_batch = next(iter(train_loader))
src, src_len, trg, trg_len = debug_batch

i = 0  # 첫 문장만
print("[DEBUG] src ids:", src[i, :src_len[i]].tolist())
print("[DEBUG] trg ids:", trg[i, :trg_len[i]].tolist())

id2src = src_vocab['id2word']
id2trg = trg_vocab['id2word']
print("[DEBUG] src tokens:", [id2src[idx] for idx in src[i, :src_len[i]].tolist()])
print("[DEBUG] trg tokens:", [id2trg[idx] for idx in trg[i, :trg_len[i]].tolist()])


seq2seq = get_module(option, src_vocab_size, trg_vocab_size, src_padded_idx, trg_padded_idx).to(device)
with torch.no_grad():
    for param in seq2seq.parameters():
        param.uniform_(-0.1, 0.1)

optimizer = optim.SGD(seq2seq.parameters(), lr=option.start_lr)
criterion = nn.CrossEntropyLoss(
    ignore_index=trg_padded_idx,
    reduction='sum'
)


print(f"[main] start training!")


best_valid_loss = float('inf')
for epoch in range(option.num_epochs):
    if epoch >= option.update_lr_epoch:
        for g in optimizer.param_groups:
            g['lr'] *= 0.5
        print(f"[Epoch {epoch}]  >> lr decayed to {optimizer.param_groups[0]['lr']:.6f}")

    # 1) Train (teacher forcing)
    train_info = train(
        seq2seq, train_loader, criterion, optimizer, device, option.grad_clip
    )
    train_loss = train_info['loss']
    train_ppl = math.exp(train_loss)

    # 2) Valid
    valid_info = valid(seq2seq, valid_loader, criterion, device)
    valid_loss = valid_info['loss']
    valid_ppl = math.exp(valid_loss)

    print(f"[Epoch {epoch}] "
          f"Train Loss: {train_loss:.4f} | Train PPL: {train_ppl:.2f} | "
          f"Valid Loss: {valid_loss:.4f} | Valid PPL: {valid_ppl:.2f}")

    # 3) save best model
    if best_valid_loss > valid_loss:
        best_valid_loss = valid_loss
        save_best_model(save_path, seq2seq, optimizer, epoch)


print(f"[main] training finished. best valid loss = {best_valid_loss:.4f}")
print(f"[main] start testing with BLEU decoding!")


load_best_model(save_path, seq2seq, optimizer)
seq2seq.eval()
test_info = eval_bleu(
    seq2seq, test_loader, criterion, device,
    vocab=trg_vocab, beam_width=5, max_len_ratio=1.5
)

test_loss = test_info['loss']
test_ppl = math.exp(test_loss)
test_bleu = test_info['bleu']

print(f"[main] Test Loss: {test_loss:.4f}, Test PPL: {test_ppl:.2f}, "
      f"Test BLEU (nltk): {test_bleu:.4f}")

save_sample(
    result_folder,
    test_info['reference_ids'], test_info['hypothese_ids'],
    test_info['reference_wds'], test_info['hypothese_wds']
)
print(f"[main] translation saved to: {result_folder}")
print("[main] done!")
