import argparse

def get_parser():
    parser = argparse.ArgumentParser()

    # For Basic
    parser.add_argument('--name', required='True')

    # For Loader
    parser.add_argument('--sources_path', default = 'src_dataset')
    parser.add_argument('--targets_path', default = 'tgt_dataset')

    parser.add_argument('--train_src', default='r_train_en.txt')
    parser.add_argument('--train_tgt', default='r_train_de.txt')
    parser.add_argument('--valid_src', default='r_dev_en.txt')
    parser.add_argument('--valid_tgt', default='r_dev_de.txt')
    parser.add_argument('--test_src',  default='r_test_en.txt')
    parser.add_argument('--test_tgt',  default='r_test_de.txt')

    parser.add_argument('--vocab_size', type = int, default = 50000)
    parser.add_argument('--max_seq_len', type = int, default = 50) #이거 local 학습에서는 50일듯?

    # For Module
    parser.add_argument('--emb_size', type = int, default = 1000)
    parser.add_argument('--hidden_size', type = int, default = 1000)

    parser.add_argument('--attention_type', choices=['non', 'global', 'local_m', 'local_p'], default='non')
    parser.add_argument('--align_func', choices=['dot', 'location', 'general'], default='location')

    parser.add_argument('--dropout', action='store_true', help='use dropout=0.2 when enabled')
    parser.add_argument('--dropout_p', type=float, default=0.0)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--input_feed', action='store_true')
    parser.add_argument('--unk_replace', action='store_true')

    # For Train
    parser.add_argument('--num_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument("--start_lr", type=float, default=1.0)
    parser.add_argument("--update_lr_epoch", type=int, default=5)


    return parser