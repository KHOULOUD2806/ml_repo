# -*- coding: utf-8 -*-
"""
Classes de base pour le projet
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import logging
from pathlib import Path

from .config import ProjectConfig, config


class BaseProcessor(ABC):
    """Classe de base pour tous les processeurs"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        self.config = config or config
        self.logger = self._setup_logger()
    
    def _setup_logger(self) -> logging.Logger:
        """Configure le logger"""
        logger = logging.getLogger(self.__class__.__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '[%(levelname)s] %(name)s: %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    @abstractmethod
    def process(self, *args, **kwargs) -> Any:
        """Méthode principale de traitement - à implémenter"""
        pass
    
    def validate_input(self, *args, **kwargs) -> bool:
        """Valide les entrées - peut être surchargée"""
        return True
    
    def validate_output(self, output: Any) -> bool:
        """Valide les sorties - peut être surchargée"""
        return output is not None


class DataLoader(BaseProcessor):
    """Classe de base pour charger des données"""
    
    def load(self, source: str, **kwargs) -> Any:
        """Charge les données depuis une source"""
        if not self.validate_input(source, **kwargs):
            raise ValueError(f"Input validation failed for source: {source}")
        
        data = self._load_data(source, **kwargs)
        
        if not self.validate_output(data):
            raise ValueError(f"Output validation failed for source: {source}")
        
        return data
    
    @abstractmethod
    def _load_data(self, source: str, **kwargs) -> Any:
        """Implémentation spécifique du chargement"""
        pass


class DataSaver(BaseProcessor):
    """Classe de base pour sauvegarder des données"""
    
    def save(self, data: Any, destination: str, **kwargs) -> bool:
        """Sauvegarde les données vers une destination"""
        if not self.validate_output(data):
            raise ValueError("Data validation failed before saving")
        
        # Créer le répertoire si nécessaire
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        success = self._save_data(data, destination, **kwargs)
        
        if success:
            self.logger.info(f"Data saved successfully to {destination}")
        else:
            self.logger.error(f"Failed to save data to {destination}")
        
        return success
    
    @abstractmethod
    def _save_data(self, data: Any, destination: str, **kwargs) -> bool:
        """Implémentation spécifique de la sauvegarde"""
        pass


class StepProcessor(BaseProcessor):
    """Classe de base pour une étape du pipeline"""
    
    def __init__(self, config: Optional[ProjectConfig] = None, step_name: str = None):
        super().__init__(config)
        self.step_name = step_name or self.__class__.__name__
        self._step_status = {
            'started': False,
            'completed': False,
            'failed': False,
            'error': None
        }
    
    def execute(self, *args, **kwargs) -> Any:
        """Exécute l'étape avec gestion d'erreurs"""
        self._step_status['started'] = True
        self._step_status['completed'] = False
        self._step_status['failed'] = False
        self._step_status['error'] = None
        
        try:
            self.logger.info(f"Starting step: {self.step_name}")
            result = self.process(*args, **kwargs)
            self._step_status['completed'] = True
            self.logger.info(f"Step completed: {self.step_name}")
            return result
        except Exception as e:
            self._step_status['failed'] = True
            self._step_status['error'] = str(e)
            self.logger.error(f"Step failed: {self.step_name} - {e}")
            raise
    
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut de l'étape"""
        return self._step_status.copy()
    
    @abstractmethod
    def process(self, *args, **kwargs) -> Any:
        """Méthode principale de traitement - à implémenter"""
        pass

