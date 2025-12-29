import os
from tqdm import tqdm
import torch

from nltk.translate.bleu_score import corpus_bleu

def save_best_model(save_path, model, optim, epoch):
    checkpoint = {
        'model': model.state_dict(),
        'optim': optim.state_dict(),
        'epoch': epoch
    }
    torch.save(checkpoint, save_path)


def load_best_model(load_path, model, optim):
    checkpoint = torch.load(load_path)
    model.load_state_dict(checkpoint['model'])
    optim.load_state_dict(checkpoint['optim'])
    return checkpoint['epoch']


def save_sample(folder, reference_ids, hypothese_ids, reference_wds, hypothese_wds):
    reference_id_path = os.path.join(folder, 'reference_ids.txt')
    hypothese_id_path = os.path.join(folder, 'hypothese_ids.txt')
    reference_wd_path = os.path.join(folder, 'reference_wds.txt')
    hypothese_wd_path = os.path.join(folder, 'hypothese_wds.txt')
    for data, file_path in zip(
        [reference_ids, hypothese_ids, reference_wds, hypothese_wds],
        [reference_id_path, hypothese_id_path, reference_wd_path, hypothese_wd_path]
    ):
        with open(file_path, 'w', encoding = 'utf-8') as text_file:
            text_file.writelines(
                [' '.join([str(item) for item in line]) + '\n'
                 for line in data]
            )


def train(module, loader, criterion, optimizer, device, clip, log_interval=1000):
    module.train()
    total_loss_sum = 0.0
    total_tokens = 0 #PAD 제외

    total_steps = len(loader)
    if total_steps == 0:
        return {"loss": 0.0}

    pad_idx = criterion.ignore_index  # PAD 토큰 인덱스

    for step, mini_batch in enumerate(tqdm(loader, total=total_steps), start=1):
        mini_batch = [data_item.to(device) for data_item in mini_batch]
        source, source_length, target, _ = mini_batch

        output = module(source, source_length, target)  # (B, T, V)
        batch_size = target.size(0)
        vocab_size = output.size(-1)

        # 1) logits / targets 정리 (B, T-1, V) → (B*(T-1), V)
        logits = output[:, 1:, :].contiguous().view(-1, vocab_size)
        targets = target[:, 1:].contiguous().view(-1)   # (B*(T-1),)

        # 2) 토큰별 loss 합
        sum_loss = criterion(logits, targets)

        # 3) backward용: 문장 수로 나누기
        loss = sum_loss / batch_size

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), clip)
        optimizer.step()

        # 4) 로깅용: 전체 토큰 수 세기 (PAD 제외)
        non_pad_mask = (targets != pad_idx)
        batch_tokens = non_pad_mask.sum().item()

        total_loss_sum += sum_loss.item()
        total_tokens += batch_tokens

        # 5) 중간 로그
        if step % log_interval == 0 or step == total_steps:
            avg = total_loss_sum / max(total_tokens, 1)
            print(
                f"  [step {step:4d}/{total_steps}] "
                f"avg_loss={avg:.4f}   (current_batch_loss={loss.item():.4f})"
            )

    # 6) 한 epoch 전체 평균 loss = 총 NLL / 총 토큰
    avg_loss = total_loss_sum / max(total_tokens, 1)
    return {'loss': avg_loss}


def valid(module, loader, criterion, device):
    module.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    pad_idx = criterion.ignore_index

    with torch.no_grad():
        for mini_batch in tqdm(loader, total=len(loader)):
            mini_batch = [data_item.to(device) for data_item in mini_batch]
            source, source_length, target, _ = mini_batch
            
            output = module(source, source_length, target)  # (B, T, V)
            batch_size = target.size(0)
            vocab_size = output.size(-1)

            logits = output[:, 1:, :].contiguous().view(-1, vocab_size)
            targets = target[:, 1:].contiguous().view(-1)

            sum_loss = criterion(logits, targets)
            non_pad_mask = (targets != pad_idx)
            batch_tokens = non_pad_mask.sum().item()

            total_loss_sum += sum_loss.item()
            total_tokens += batch_tokens

    avg_loss = total_loss_sum / max(total_tokens, 1)
    return {'loss': avg_loss}


def eval_bleu(module, loader, criterion, device, vocab,
              beam_width=5, max_len_ratio=1.5):
    module.eval()

    total_loss_sum = 0.0
    total_tokens = 0

    reference_ids = []
    hypothese_ids = []
    reference_wds = []
    hypothese_wds = []

    pad_idx = criterion.ignore_index
    SOS_IDX = vocab['word2id'][vocab['special']['SOS_TOKEN']]
    EOS_IDX = vocab['word2id'][vocab['special']['EOS_TOKEN']]

    with torch.no_grad():
        for mini_batch in tqdm(loader, total=len(loader), desc="Batches"):
            mini_batch = [data_item.to(device) for data_item in mini_batch]
            source, source_length, target, _ = mini_batch

            output = module(source, source_length, target)
            batch_size = target.size(0)
            vocab_size = output.size(-1)

            logits = output[:, 1:, :].contiguous().view(-1, vocab_size)
            targets = target[:, 1:].contiguous().view(-1)

            sum_loss = criterion(logits, targets) 

            non_pad_mask = (targets != pad_idx)
            batch_tokens = non_pad_mask.sum().item()

            total_loss_sum += sum_loss.item()
            total_tokens += batch_tokens

            batch_size = source.size(0)

            for i in tqdm(range(batch_size),
                          desc="Decoding (sentences)", leave=False):
                ref_ids = target[i, 1:].tolist()
                if EOS_IDX in ref_ids:
                    cut = ref_ids.index(EOS_IDX)
                    ref_ids = ref_ids[:cut]

                reference_ids.append(ref_ids)
                reference_wds.append(
                    [vocab['id2word'].get(wid) for wid in ref_ids]
                )

                src_single = source[i:i + 1]
                src_len_single = source_length[i:i + 1]

                src_len_i = int(source_length[i].item())
                max_len = max(1, int(src_len_i * max_len_ratio))

                hyps = module.predict(
                    src_single,
                    src_len_single,
                    max_len=max_len,
                    trg_bos_idx=SOS_IDX,
                    trg_eos_idx=EOS_IDX,
                    beam_width=beam_width
                )

                if len(hyps) == 0:
                    hyp_ids = []
                else:
                    hyp_ids = hyps[0]
                    if EOS_IDX in hyp_ids:
                        cut = hyp_ids.index(EOS_IDX)
                        hyp_ids = hyp_ids[:cut]

                hypothese_ids.append(hyp_ids)
                hypothese_wds.append(
                    [vocab['id2word'].get(wid) for wid in hyp_ids]
                )

    avg_loss = total_loss_sum / max(total_tokens, 1)
    bleu4 = corpus_bleu([[ref] for ref in reference_ids], hypothese_ids)
    bleu4 = round(bleu4, 4)

    return {
        'loss': avg_loss,
        'bleu': bleu4,
        'reference_ids': reference_ids,
        'hypothese_ids': hypothese_ids,
        'reference_wds': reference_wds,
        'hypothese_wds': hypothese_wds
    }