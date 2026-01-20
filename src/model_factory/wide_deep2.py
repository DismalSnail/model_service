import asyncio

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score
)

from src.model_factory.trainer.trainer import Trainer
from src.model_factory.model.basic_rnn import BasicRNN
from src.model_factory.model.wide_deep import WideDeep

from src.model_factory.trainer.metrics import F1Score, Accuracy
from src.model_factory.preprocessing.text_preprocessor import TextPreprocessor


file_path = "data/data_new.csv"
file = open(file_path, "r", encoding="utf-8")

ff = file.readlines()
data_arr = []
data_index = 0
for item in ff:
    item_arr = item.split("|++|")
    sample_data_obj = {
        "content": item_arr[0],
        "data_type": item_arr[1].strip()
    }
    data_arr.append(sample_data_obj)
    data_index += 1
file.close()
data_type_arr = ['充电设备','传感器','化妆品','计算机','食品','显示器']

for line in data_arr:
    data_type = line['data_type']
    index = data_type_arr.index(data_type)
    line['data_type'] = index

df: pd.DataFrame =  pd.DataFrame(data_arr)

df.columns = ["content","label"]

train, test = train_test_split(df, train_size=0.9, random_state=1, stratify=df.label)

text_preprocessor = TextPreprocessor(
    text_col="content", max_vocab=3000, min_freq=2, maxlen=120, n_cpus=1
)

X_text_tr = text_preprocessor.fit_transform(train)
itos = text_preprocessor.vocab.itos

vocab_json = {}
for i,ito in enumerate(itos):
    vocab_json[ito] = i
tokenizer_json = {
    "vocab":vocab_json
}
tokenizer = json.dumps(tokenizer_json, ensure_ascii=False)



X_text_te = text_preprocessor.transform(pd.DataFrame([{'content':'本发明是一种油包水乳液型防晒化妆品，具有较强的紫外线防护作用，同时无防晒化妆品特有的刺激性气味，使用时给人平滑和良好的檐篷感，使用时无粗糙和粘附感。 根据本发明的油包水乳液型防晒化妆品， 与此不同的是，该化妆品含有氧化锌微粒，由疏水氧化硅(A)，挥发氢碳(B)，挥发二甲基苯(C)和(D)任意半固态油，这些半固态油的添加量低于总防晒量的3%或45%。 具体地说，最好是油包水乳化型防晒化妆品中还含有半固态油，半固态油的含量与防晒化妆品总量相比在0.1%~3%wt%之间。'}]))

basic_rnn = BasicRNN(
    vocab_size=len(text_preprocessor.vocab.itos),
    embed_dim=300,
    hidden_dim=128,
    n_layers=3,
    rnn_dropout=0.2,
    head_hidden_dims=[128, 64, 32, 16],
)

model = WideDeep(deep_text=basic_rnn, pred_dim=len(data_type_arr))

trainer = Trainer(
    model,
    objective="multiclass",
    metrics=[Accuracy, F1Score(average=True)],
)

async def fit():
    await trainer.fit(
        x_text=X_text_tr,
        target=train.label.values,
        n_epochs=10,
        # n_epochs=5,
        batch_size=256
    )
    preds_text = trainer.predict_proba(x_text=X_text_te, batch_size=1)
    pred_text_class = np.argmax(preds_text, 1)
    acc_text = accuracy_score(test.label, pred_text_class)
    print(acc_text)

loop = asyncio.new_event_loop()
loop.run_until_complete(fit())



