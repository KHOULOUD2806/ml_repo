"""
Model training classes - each model has its own trainer class
"""
from typing import TYPE_CHECKING
from abc import ABC, abstractmethod
from models.catboost.catboost_model import CatBoostModel
from models.xgboost.xgboost_model import XGBoostModel
from models.cnn.cnn_model import CNNModel
from models.cnn.cnn_2nx512_model import CNN2Nx512Model
from collections import Counter
from utils.statics import MAX_IMAGES

if TYPE_CHECKING:
    from training.run_manager import RunManager


class BaseModelTrainer(ABC):
    """Abstract base class for model trainers"""
    
    @abstractmethod
    def train(self, X_train, y_train, X_val, y_val, X_test, y_test, 
              run_manager: 'RunManager', **kwargs):
        """Train model and return (model, metrics)"""
        pass


class CatBoostTrainer(BaseModelTrainer):
    """Trainer for CatBoost models"""
    
    def train(self, X_train, y_train, X_val, y_val, X_test, y_test,
              run_manager: 'RunManager', label_counts: Counter = None, **kwargs):
        """Train CatBoost model"""
        model = CatBoostModel(label_counts)
        model.fit(X_train, y_train, X_val, y_val)
        metrics = model.get_metrics(X_test, y_test)
        run_manager.save_model(model.model, "catboost")
        return model, metrics


class XGBoostTrainer(BaseModelTrainer):
    """Trainer for XGBoost models"""
    
    def train(self, X_train, y_train, X_val, y_val, X_test, y_test,
              run_manager: 'RunManager', **kwargs):
        """Train XGBoost model"""
        model = XGBoostModel()
        model.fit(X_train, y_train, X_val, y_val)
        metrics = model.get_metrics(X_test, y_test)
        run_manager.save_model(model.model, "xgboost")
        return model, metrics


class CNNTrainer(BaseModelTrainer):
    """Trainer for CNN models"""
    
    def train(self, X_train, y_train, X_val, y_val, X_test, y_test,
              run_manager: 'RunManager', cnn_data=None, **kwargs):
        """Train CNN model"""
        model = CNNModel()
        (emb_a_train, emb_b_train), (emb_a_val, emb_b_val), (emb_a_test, emb_b_test) = cnn_data
        model.fit((emb_a_train, emb_b_train), y_train, (emb_a_val, emb_b_val), y_val)
        metrics = model.get_metrics((emb_a_test, emb_b_test), y_test)
        run_manager.save_model(model.model, "cnn")
        return model, metrics


class CNN2Nx512Trainer(BaseModelTrainer):
    """Trainer for CNN 2Nx512 models"""
    
    def train(self, X_train, y_train, X_val, y_val, X_test, y_test,
              run_manager: 'RunManager', cnn_2nx512_data=None, **kwargs):
        """Train CNN 2Nx512 model"""
        clip_emb_train, metadata_train, sim_train = cnn_2nx512_data[0]
        clip_emb_val, metadata_val, sim_val = cnn_2nx512_data[1]
        clip_emb_test, metadata_test, sim_test = cnn_2nx512_data[2]
        from utils.statics import METADATA_DIM
        metadata_dim = metadata_train.shape[1] if len(metadata_train.shape) > 1 else METADATA_DIM
        model = CNN2Nx512Model(metadata_dim=metadata_dim, max_images=MAX_IMAGES)
        model.fit((clip_emb_train, metadata_train, sim_train), y_train,
                  (clip_emb_val, metadata_val, sim_val), y_val)
        metrics = model.get_metrics((clip_emb_test, metadata_test, sim_test), y_test)
        run_manager.save_model(model.model, "cnn_2nx512")
        return model, metrics


# Legacy function wrappers for backward compatibility
def train_catboost_model(X_train, y_train, X_val, y_val, X_test, y_test, 
                         label_counts, run_manager: 'RunManager'):
    """Train CatBoost model (legacy wrapper)"""
    trainer = CatBoostTrainer()
    return trainer.train(X_train, y_train, X_val, y_val, X_test, y_test,
                        run_manager, label_counts=label_counts)


def train_xgboost_model(X_train, y_train, X_val, y_val, X_test, y_test, run_manager: 'RunManager'):
    """Train XGBoost model (legacy wrapper)"""
    trainer = XGBoostTrainer()
    return trainer.train(X_train, y_train, X_val, y_val, X_test, y_test, run_manager)


def train_cnn_model(cnn_data, y_train, y_val, y_test, run_manager: 'RunManager'):
    """Train CNN model (legacy wrapper)"""
    trainer = CNNTrainer()
    return trainer.train(None, y_train, None, y_val, None, y_test, run_manager, cnn_data=cnn_data)


def train_cnn_2nx512_model(cnn_2nx512_data, y_train, y_val, y_test, run_manager: 'RunManager'):
    """Train CNN 2Nx512 model (legacy wrapper)"""
    trainer = CNN2Nx512Trainer()
    return trainer.train(None, y_train, None, y_val, None, y_test, run_manager, 
                        cnn_2nx512_data=cnn_2nx512_data)
