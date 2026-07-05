"""Configuration pytest racine : garantit que le paquet `model` est importable
quel que soit le répertoire depuis lequel `pytest` est invoqué."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
