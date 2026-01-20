"""
    1.根据识别语言，获取中文或英文切分选择器
    2.根据切分结构，实现切分后的词汇表
"""
import re,os
import numpy as np

# 切分类型
from collections import Counter, defaultdict
from types import SimpleNamespace

from src.model_factory.loader.split.cn_split import ChineseSplit
from src.model_factory.loader.split.en_split import EnglishSplit
from src.model_factory.loader.split.common_split import CommonSplit

from src.model_factory.utils.wdtypes import (
    List,
    Union,
    Tokens,
    Optional,
    Collection
)

def num_cpus() -> Optional[int]:
    "Get number of cpus"
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        return os.cpu_count()

_default_cpus = min(16, num_cpus())

defaults = SimpleNamespace(
    cpus=_default_cpus, cmap="viridis", return_fig=False, silent=False
)

BOS, EOS, FLD, UNK, PAD = "xxbos", "xxeos", "xxfld", "xxunk", "xxpad"
TK_MAJ, TK_UP, TK_REP, TK_WREP = "xxmaj", "xxup", "xxrep", "xxwrep"
defaults.text_spec_tok = [UNK, PAD, BOS, EOS, FLD, TK_MAJ, TK_UP, TK_REP, TK_WREP]

# 语言正则
patterns = {
    'cn': re.compile(r'[\u4e00-\u9fff]'),
    'en': re.compile(r'[a-zA-Z]'),
    'jp': re.compile(r'[\u3040-\u309f\u30a0-\u30ff]'),
    'kr': re.compile(r'[\uac00-\ud7ff]'),
    'rs': re.compile(r'[а-яА-Я]')
}

class Selector:
    """
    分词选择器，根据语言识别采用哪种选择器
    """

    def __init__(self, text:str, split_type:str="cn"):
        self.split_type = split_type
        self.text = text

    def language_predict(self) -> str:
        """
        检测文本语言
        """
        for lang, pattern in self.patterns.items():
            if pattern.search(self.text):
                return lang
        return 'unKnow'
    
    def select(self, split_type:str)->CommonSplit:
        """
        返回切分对象
        :param split_type:
        :return:
        """
        if split_type != '':
            self.split_type = split_type
        else:
            split_type_tmp = self.language_predict()
            if split_type_tmp != 'unKnow':
                self.split_type = split_type_tmp
        # 定义切分器
        common_split = None
        if self.split_type == 'cn':
            common_split = ChineseSplit()
        elif self.split_type == 'en':
            common_split = EnglishSplit()
        # 返回切分器
        return common_split


class Vocabulary:
    """
    词汇量对象，用于文本总词汇有多少
    """
    def __init__(self, common_split:CommonSplit = None):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.idx = 2
        self.common_split = common_split

    def build_vocab(self, texts, min_freq=2):
        """
        统计词频，构建词汇表
        :param texts:
        :param min_freq:
        :return:
        """
        # 统计词频
        word_counter = Counter()
        for text in texts:
            words = self.common_split.split(text=text)
            word_counter.update(words)
        # 构建词汇表
        for word, count in word_counter.items():
            if count >= min_freq:
                self.word2idx[word] = self.idx
                self.idx2word[self.idx] = word
                self.idx += 1

    def __len__(self):
        """
        长度
        :return:
        """
        return len(self.word2idx)

class Vocab:
    """
    词汇量对象，用于文本总词汇有多少
    """

    def __init__(
        self,
        max_vocab: int,
        min_freq: int,
        pad_idx: Optional[int] = None,
        special_cases: Optional[Collection[str]] = None,
    ):
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.pad_idx = pad_idx
        self.special_cases = (
            special_cases if special_cases is not None else defaults.text_spec_tok
        )

    def set_stoi(self,stoi):
        self.stoi = stoi

    def create(
        self,
        tokens: Tokens,
    ) -> "Vocab":

        freq = Counter(p for o in tokens for p in o)
        itos = [o for o, c in freq.most_common(self.max_vocab) if c >= self.min_freq]
        for o in reversed(self.special_cases):  # type: ignore[arg-type]
            if o in itos:
                itos.remove(o)
            itos.insert(0, o)

        if self.pad_idx is not None and self.pad_idx != 1:
            itos.remove(PAD)
            itos.insert(self.pad_idx, PAD)
            # get the new 'xxunk' index
            xxunk_idx = np.where([el == "xxunk" for el in itos])[0][0]
        else:
            xxunk_idx = 0

        itos = itos[: self.max_vocab]
        if (
            len(itos) < self.max_vocab
        ):  # Make sure vocab size is a multiple of 8 for fast mixed precision training
            while len(itos) % 8 != 0:
                itos.append("xxfake")

        self.itos = itos
        self.stoi = defaultdict(
            lambda: xxunk_idx, {v: k for k, v in enumerate(self.itos)}
        )

        return self

    def fit(
        self,
        tokens: Tokens,
    ) -> "Vocab":
        """
        Calls the `create` method. I simply want to honor fast ai naming, but
        for consistency with the rest of the library I am including a fit method
        """
        return self.create(tokens)

    def numericalize(self, t: Collection[str]) -> List[int]:
        """Convert a list of tokens ``t`` to their ids.

        Returns
        -------
        List[int]
            List of '_numericalsed_' tokens
        """
        return [self.stoi[w] for w in t]

    def transform(self, t: Collection[str]) -> List[int]:
        """
        Calls the `numericalize` method. I simply want to honor fast ai naming,
        but for consistency with the rest of the library I am including a
        transform method
        """
        return self.numericalize(t)

    def textify(self, nums: Collection[int], sep=" ") -> Union[str, List[str]]:
        """Convert a list of ``nums`` (or indexes) to their tokens.

        Returns
        -------
        List[str]
            List of tokens
        """
        return (
            sep.join([self.itos[i] for i in nums])
            if sep is not None
            else [self.itos[i] for i in nums]
        )

    def inverse_transform(
        self, nums: Collection[int], sep=" "
    ) -> Union[str, List[str]]:
        """
        Calls the `textify` method. I simply want to honor fast ai naming, but
        for consistency with the rest of the library I am including an
        inverse_transform method
        """
        # I simply want to honor fast ai naming, but for consistency with the
        # rest of the library I am including an inverse_transform method
        return self.textify(nums, sep)

    def __getstate__(self):
        return {"itos": self.itos}

    def __setstate__(self, state: dict):
        self.itos = state["itos"]
        self.stoi = defaultdict(int, {v: k for k, v in enumerate(self.itos)})
