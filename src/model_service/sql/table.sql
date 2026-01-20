-- ----------------------------
-- 1、模型任务表
-- ----------------------------
create table tb_vista_model_task (
  id                bigint(64)      not null                   comment '编号',
  model_type        char(1)                                    comment '显示类型（0 wide&deep、 1 deepFM、 2 XDeepFM）',
  model_name        varchar(200)                               comment '模型名称',
  task_name         varchar(500)                               comment '任务名称',
  model_status      char(1)                                    comment '模型状态',
  model_processing  varchar(100)                               comment '模型进度',
  model_param       varchar(500)                               comment '模型参数',
  model_path        varchar(500)                               comment '模型生成路径',
  gpu_core          bigint(64)                                 comment 'GPU核心数',
  start_time        datetime                                   comment '训练开始时间',
  end_time          datetime                                   comment '训练结束时间',
  create_by         varchar(64)     default ''                 comment '创建者',
  create_time 	    datetime                                   comment '创建时间',
  update_by         varchar(64)     default ''                 comment '更新者',
  update_time       datetime                                   comment '更新时间',
  primary key (id)
) engine=innodb auto_increment=1 comment = 'VISTA模型任务';

-- ----------------------------
-- 2、训练数据集
-- ----------------------------
create table tb_vista_train_data (
  id                bigint(64)      not null                   comment '编号',
  data_id           bigint(64)      not null                   comment '数据集ID',
  content           LONGTEXT        not null                   comment '内容',
  label_code        varchar(500)    not null                   comment '标注结果标签值',
  label_name        varchar(500)    not null                   comment '标注结果标签名称',
  is_train          char(1)                                    comment '是否已训练',
  create_time 	    datetime                                   comment '创建时间',
  update_time       datetime                                   comment '更新时间',
  primary key (id)
) engine=innodb auto_increment=1 comment = 'VISTA训练数据集';


