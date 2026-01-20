import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score
)

from src.model_factory.trainer.trainer import Trainer
from src.model_factory.model.basic_rnn import BasicRNN
from src.model_factory.model.wide_deep import WideDeep

from src.model_factory.trainer.metrics import F1Score, Accuracy
from src.model_factory.preprocessing.text_preprocessor import TextPreprocessor


file_path = "data/data_new.csv";
file = open(file_path, "r", encoding="utf-8")

ff = file.readlines()
data_arr = []
data_index = 0
for item in ff:
    if data_index != 0:
        last_index = item.rfind(",")
        content = item[0:last_index].strip()
        data_type = item[last_index+1:].strip()
        sample_data_obj = {
            "content": item[0:last_index].strip(),
            "data_type": item[last_index+1:].strip()
        }
        data_arr.append(sample_data_obj)
    data_index += 1
file.close()
data_type_arr = ['信息软件','科学技术','交通运输仓储邮政','租赁法律','制造业','采矿','卫生医疗','国际组织','政府组织','房地产','农业','金融','水利环境','教育','建筑','文体娱乐','住宿餐饮','电力燃气水生产']
for line in data_arr:
    data_type = line['data_type']
    index = data_type_arr.index(data_type)
    line['data_type'] = index

df: pd.DataFrame =  pd.DataFrame(data_arr)

df.columns = ["content","label"]

# we are not going to carry any hyperparameter optimization so no need of
# validation set
train, test = train_test_split(df, train_size=0.8, random_state=1, stratify=df.label)

text_preprocessor = TextPreprocessor(
    text_col="content", max_vocab=30000, min_freq=2, maxlen=120, n_cpus=1
)

X_text_tr = text_preprocessor.fit_transform(train)
X_text_te = text_preprocessor.transform(test)

basic_rnn = BasicRNN(
    vocab_size=len(text_preprocessor.vocab.itos),
    embed_dim=300,
    hidden_dim=256,
    n_layers=2,
    rnn_dropout=0.2,
    head_hidden_dims=[256, 128, 64],
)

model = WideDeep(deep_text=basic_rnn, pred_dim=len(data_type_arr))

trainer = Trainer(
    model,
    objective="multiclass",
    metrics=[Accuracy, F1Score(average=True)],
)

trainer.fit(
    x_text=X_text_tr,
    target=train.label.values,
    n_epochs=1,
    # n_epochs=5,
    batch_size=256,
)

preds_text = trainer.predict_proba(x_text=X_text_te)
pred_text_class = np.argmax(preds_text, 1)
acc_text = accuracy_score(test.label, pred_text_class)
print(acc_text)