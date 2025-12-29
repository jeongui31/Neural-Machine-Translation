import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from parser import get_parser

class Encoder(nn.Module):
    def __init__(self, vocab_size, pad_idx, emb_size, hidden_size, dropout_p):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout_p)
        self.lstm = nn.LSTM(
            input_size=emb_size,
            hidden_size=hidden_size,
            num_layers=4,
            dropout=dropout_p,
            batch_first=True,
        )

    def forward(self, src, src_len):
        """
        - src : (batch_size, max_src_len)
        - src_len : (batch_size,)
        - enc_hiddens : (batch_size, max_src_len, hidden_size)
        - enc_last_hidden : (num_layers, batch_size, hidden_size)
        """
        embedded = self.dropout(self.embedding(src))
        packed_emb = pack_padded_sequence(
            embedded,
            src_len.to('cpu'),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, enc_last_hidden = self.lstm(packed_emb)
        enc_hiddens, _ = pad_packed_sequence(packed_outputs, batch_first=True)
        return enc_hiddens, enc_last_hidden


class Attention(nn.Module):
    def __init__(self, hidden_size, align_func='location', max_src_len=None):
        super(Attention, self).__init__()
        
        self.align_func = align_func
        if align_func == 'location':
            self.Wa = nn.Linear(hidden_size, max_src_len, bias=False)
        elif align_func == 'general':
            self.Wa = nn.Linear(hidden_size, hidden_size, bias=False)

    def score(self, dec_hidden_t, enc_hiddens):
        """
        - dec_hidden_t : (batch_size, hidden_size)
        - enc_hiddens : (batch_size, max_src_len, hidden_size)
        - projected_enc : (batch_size, max_src_len, hidden_size)
        - score : (B, S, H) · (B, H, 1) → (B, S, 1) → (batch_size, max_src_len)
        """
        if self.align_func == 'location':
            full_score = self.Wa(dec_hidden_t)
            S = enc_hiddens.size(1) # 현재 batch의 실제 길이 S만큼 사용
            score = full_score[:, :S]
            return score

        elif self.align_func == 'general':
            projected_enc = self.Wa(enc_hiddens)
            score = torch.bmm(projected_enc, dec_hidden_t.unsqueeze(2)).squeeze(2)
            return score

        elif self.align_func == 'dot':
            score = torch.bmm(enc_hiddens, dec_hidden_t.unsqueeze(2)).squeeze(2)
            return score

        else:
            raise ValueError(f"Unknown align_func: {self.align_func}")

    def forward(self, dec_hidden_t, enc_hiddens, src_mask=None):
        """
        - attn_scores : (batch_size, max_src_len)
        - attn_weights : (batch_size, max_src_len)
        - context_vec : (batch_size, hidden_size)
        """
        attn_scores = self.score(dec_hidden_t, enc_hiddens)
        if src_mask is not None:
            attn_scores = attn_scores.masked_fill(~src_mask, float('-inf'))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        context_vec = torch.bmm(attn_weights.unsqueeze(1), enc_hiddens).squeeze(1)

        return context_vec, attn_weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, pad_idx, emb_size, hidden_size,
                 dropout_p, attention_type='non', align_func='dot', 
                 max_src_len=None, input_feed=False, window_size=10):
        super(Decoder, self).__init__()
        self.attention_type = attention_type
        self.window_size = window_size

        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout_p)

        self.use_input_feed = input_feed
        if input_feed:
            lstm_input_size = emb_size + hidden_size
            self.init_context = nn.Parameter(torch.zeros(1, hidden_size))
        else:
            lstm_input_size = emb_size

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=4,
            dropout=dropout_p,
            batch_first=True,
        )

        if attention_type in ['global', 'local_m', 'local_p']:
            self.attention = Attention(hidden_size, align_func, max_src_len)
            self.linear = nn.Linear(hidden_size * 2, hidden_size)
        if attention_type == 'local_p':
            self.Wp = nn.Linear(hidden_size, hidden_size, bias=True)
            self.vp = nn.Linear(hidden_size, 1, bias=False)
            self.sigma = window_size / 2.0

        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, y_prev, dec_last_hidden, src_len, dec_context=None,
                enc_hiddens=None, src_mask=None, step_t=None):
        """
        - dec_context : (batch_size, hidden_size)
        - lstm_input : (batch_size, 1, lstm_input_size) *각 디코딩 스텝에서 하나의 timestep 만 처리하고자
        - dec_hidden_t : (batch_size, hidden_size)
        - context : (batch_size, hidden_size)
        - attn_input : (batch_size, 2 * hidden_size)
        - attn_hidden : (batch_size, hidden_size)
        - logits : (batch_size, trg_vocab_size)
        """
        # 1) embedding
        embedded = self.dropout(self.embedding(y_prev))

        # 2) LSTM
        if self.use_input_feed:
            if dec_context is None:
                batch_size = embedded.size(0)
                dec_context = self.init_context.expand(batch_size, -1)
            lstm_input = torch.cat([embedded, dec_context], dim=-1).unsqueeze(1)
        else:
            lstm_input = embedded.unsqueeze(1)

        lstm_out, dec_last_hidden = self.lstm(lstm_input, dec_last_hidden)
        dec_hidden_t = lstm_out.squeeze(1)
        next_dec_context = None

        # 3) attention
        if self.attention_type == 'global':
            context, _ = self.attention(dec_hidden_t, enc_hiddens, src_mask)
            attn_input = torch.cat([dec_hidden_t, context], dim=-1)
            attn_hidden = torch.tanh(self.linear(attn_input))
            logits = self.fc_out(attn_hidden)
            next_dec_context = attn_hidden

        elif self.attention_type == 'local_m':
            S = enc_hiddens.size(1)
            D = self.window_size

            if step_t is None:
                center = 0
            else:
                center = min(step_t, S-1)
            
            left = max(0, center - D)
            right = min(S, center + D + 1)
            enc_window = enc_hiddens[:, left:right, :]

            context, _ = self.attention(dec_hidden_t, enc_window, src_mask=None)
            attn_input = torch.cat([dec_hidden_t, context], dim=-1)
            attn_hidden = torch.tanh(self.linear(attn_input))
            logits = self.fc_out(attn_hidden)
            next_dec_context = attn_hidden

        elif self.attention_type == 'local_p':
            """
            - p_t : (batch_size,)
            - base_scores : (batch_size, max_src_len)
            - positions : (max_src_len,) → (batch_size, max_src_len)
            - diff : (batch_size, max_src_len)
            - gauss : (batch_size, max_src_len)
            """
            batch_size, S, hidden_size = enc_hiddens.size() # S = 실제 텐서의 시퀀스 길이 (최대 52)

            p_t = self.vp(torch.tanh(self.Wp(dec_hidden_t)))
            p_t = torch.sigmoid(p_t).squeeze(-1) * src_len.to(p_t.device).float()

            _, align = self.attention(dec_hidden_t, enc_hiddens, src_mask)

            positions = torch.arange(S, device=enc_hiddens.device).float()
            positions = positions.unsqueeze(0).expand(batch_size, -1)

            diff = positions - p_t.unsqueeze(1) 
            gauss = torch.exp(-(diff ** 2) / (2 * (self.sigma ** 2)))

            a_t = align * gauss
            window_mask = (positions >= (p_t.unsqueeze(1) - self.window_size)) & \
                          (positions <= (p_t.unsqueeze(1) + self.window_size))
            a_t = a_t.masked_fill(~window_mask, 0.0)

            a_t = a_t / (a_t.sum(dim=-1, keepdim=True) + 1e-9) #이거 tmux 3번에서 추가함
            
            context = torch.bmm(a_t.unsqueeze(1), enc_hiddens).squeeze(1)
            attn_input = torch.cat([dec_hidden_t, context], dim=-1)
            attn_hidden = torch.tanh(self.linear(attn_input))
            logits = self.fc_out(attn_hidden)
            next_dec_context = attn_hidden
            
        else: # no attention
            logits = self.fc_out(dec_hidden_t)

        return logits, dec_last_hidden, next_dec_context


class BeamSearchNode:
    def __init__(self, token_id, log_prob, dec_last_hidden, dec_context, prev_node):
        self.token_id = token_id              # 현재 단어 index (scalar tensor)
        self.log_prob = log_prob              # 현재 단어 log 확률 (scalar tensor)
        self.dec_last_hidden = dec_last_hidden  # decoder state (h, c)
        self.dec_context = dec_context
        self.prev_node = prev_node            # 이전 beam 노드

        if prev_node is None:
            self.sent_log_prob = log_prob     # 지금까지 문장 log prob 합
            self.sent_len = 1                 # 지금까지 문장 길이
        else:
            self.sent_log_prob = prev_node.sent_log_prob + log_prob
            self.sent_len = prev_node.sent_len + 1

        # 평균 log prob로 score 정규화
        self.score = self.sent_log_prob / self.sent_len
        

class Seq2Seq(nn.Module):
    def __init__(self, src_vocab_size, src_pad_idx,
                 trg_vocab_size, trg_pad_idx,
                 emb_size, hidden_size, dropout_p, input_feed,
                 attention_type='non', align_func='dot', max_src_len=None):
        super(Seq2Seq, self).__init__()

        self.src_vocab_size = src_vocab_size
        self.trg_vocab_size = trg_vocab_size
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx

        self.encoder = Encoder(
            src_vocab_size, src_pad_idx,
            emb_size, hidden_size, dropout_p
        )

        self.decoder = Decoder(
            trg_vocab_size, trg_pad_idx,
            emb_size, hidden_size, dropout_p,
            attention_type=attention_type,
            align_func=align_func,
            max_src_len=max_src_len,
            input_feed=input_feed,
        )

    def forward(self, src, src_len, trg): 
        """
        - enc_hiddens : (batch_size, max_src_len, hidden_size)
        - enc_last_hidden : (num_layers, batch_size, hidden_size)
        - logits_seq : (batch_size, trg_max_len, trg_vocab_size)
        - y_prev : (batch_size,)
        """
        batch_size, trg_max_len = trg.shape
        enc_hiddens, enc_last_hidden = self.encoder(src, src_len)
        src_mask = (src != self.src_pad_idx)

        logits_seq = torch.zeros(batch_size, trg_max_len, self.trg_vocab_size, device=src.device)

        dec_last_hidden = enc_last_hidden # 디코더 hidden state 초기값 = 인코더 마지막 hidden
        dec_context = None # for input_feed
        y_prev = trg[:, 0]  # 첫 입력 <BOS>

        for t in range(1, trg_max_len):
            logits_t, dec_last_hidden, dec_context = self.decoder( # decoder forward() 호출
                y_prev,
                dec_last_hidden,
                src_len,
                dec_context=dec_context,
                enc_hiddens=enc_hiddens,
                src_mask=src_mask,
                step_t=t-1
            )
            logits_seq[:, t, :] = logits_t
            y_prev = trg[:, t] # teacher forcing

        return logits_seq

    @torch.no_grad()
    def predict(self, src, src_len, max_len,
                trg_bos_idx, trg_eos_idx, beam_width=5):
        assert src.shape[0] == 1, "predict()는 batch_size=1만 지원"

        enc_hiddens, enc_last_hidden = self.encoder(src, src_len)
        S = enc_hiddens.size(1)
        src_mask = (src[:, :S] != self.src_pad_idx)

        # 초기 입력 <BOS>
        y_prev = torch.full(
            (1,), fill_value=trg_bos_idx,
            dtype=src.dtype, device=src.device
        )

        live_nodes = []       # 아직 EOS 안 나온 beam들
        finished_nodes = []   # EOS로 끝난 문장들
        decoding_step = 0

        # 1) 첫 step: BOS에서 top-k 시작
        logits_0, dec_last_hidden_0, dec_context_0 = self.decoder(
            y_prev, 
            enc_last_hidden,
            src_len,
            dec_context=None,
            enc_hiddens=enc_hiddens,
            src_mask=src_mask,
            step_t=0
        )
        log_probs_0 = torch.log_softmax(logits_0.squeeze(0), dim=0)  # (V,)
        topk_log_p, topk_idx = torch.topk(log_probs_0, beam_width)

        for idx, log_p in zip(topk_idx, topk_log_p):
            live_nodes.append(BeamSearchNode(idx, log_p, dec_last_hidden_0, dec_context_0, None))

        # 2) beam search 반복
        while len(finished_nodes) < beam_width and decoding_step < max_len:
            decoding_step += 1
            candidate_nodes = []

            for node in live_nodes:
                # 이전 단어를 decoder 입력으로 사용
                y_prev = node.token_id.reshape(1).to(src.device)  # (1,)
                logits_t, dec_last_hidden_t, dec_context_t = self.decoder(
                    y_prev, 
                    node.dec_last_hidden,
                    src_len,
                    dec_context=node.dec_context,
                    enc_hiddens=enc_hiddens,
                    src_mask=src_mask,
                    step_t=decoding_step
                )
                log_probs_t = torch.log_softmax(logits_t.squeeze(0), dim=0)  # (V,)

                topk_log_p, topk_idx = torch.topk(
                    log_probs_t,
                    beam_width - len(finished_nodes)
                )

                for idx, log_p in zip(topk_idx, topk_log_p):
                    new_node = BeamSearchNode(
                        idx, log_p,
                        dec_last_hidden_t,
                        dec_context_t,
                        node
                    )
                    candidate_nodes.append(new_node)

            # score 기준으로 상위 beam_width - len(finished)만 유지
            candidate_nodes = sorted(
                candidate_nodes,
                key=lambda n: n.score,
                reverse=True
            )

            new_live_nodes = []
            for node in candidate_nodes:
                if node.token_id.item() == trg_eos_idx:
                    finished_nodes.append(node)
                    if len(finished_nodes) == beam_width:
                        break
                else:
                    new_live_nodes.append(node)

                if len(new_live_nodes) == beam_width - len(finished_nodes):
                    break

            live_nodes = new_live_nodes
            if not live_nodes:
                break

        # 아직 EOS를 못 만난 노드들이 남아 있으면 그것도 결과에 포함
        if len(finished_nodes) == 0:
            finished_nodes = live_nodes

        # 3) 문장 복원
        all_outputs = []
        for node in finished_nodes:
            token_ids = []
            cur = node
            while cur is not None:
                token_ids.append(cur.token_id.item())
                cur = cur.prev_node
            token_ids = token_ids[::-1]  # 역순 -> 정순
            all_outputs.append(token_ids)

        return all_outputs


def get_module(option, src_vocab_size, trg_vocab_size, src_padded_idx, trg_padded_idx):
    return Seq2Seq(
        src_vocab_size=src_vocab_size,
        src_pad_idx=src_padded_idx,
        trg_vocab_size=trg_vocab_size,
        trg_pad_idx=trg_padded_idx,
        emb_size=option.emb_size,
        hidden_size=option.hidden_size,
        dropout_p=option.dropout_p,
        input_feed=option.input_feed,
        attention_type=option.attention_type,
        align_func=option.align_func,
        max_src_len=option.max_seq_len+2,
    )