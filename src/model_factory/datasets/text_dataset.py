
import torch

from torch.utils.data import Dataset
from src.model_factory.loader.split.common_split import CommonSplit

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, common_split:CommonSplit, max_length=100):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.common_split =common_split
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # 分词
        words = list(self.common_split.split(text=text))

        # 转换为索引序列
        indices = [self.vocab.get(word, self.vocab['<UNK>']) for word in words]

        # 截断或填充
        if len(indices) > self.max_length:
            indices = indices[:self.max_length]
        else:
            indices = indices + [self.vocab['<PAD>']] * (self.max_length - len(indices))

        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)
