1.采集数据
python expert_recording_ros.py cotton_picking --samples 1000
2.模仿学习训练
python imitation_learning_uncertainty_ros.py expert_data/cotton_picking --samples 1000 --epochs 200
3.评估模型效果
python test_ros.py bc cotton_picking ./expert_model/cotton_picking_50 --episodes 10