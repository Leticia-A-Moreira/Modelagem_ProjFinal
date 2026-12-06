"""Pacote da Pessoa 2: super-resolução, segmentação SAM 2 e análise temporal.

Organiza a lógica mensurável (tipos, atributos de máscara, deslocamento, logging e
serialização) em módulos puros, mantendo os modelos pesados (YOLO, SAM 2, EDSR) atrás
de interfaces finas.
"""

from p2.tipos import Atributos, Box, Mask

__all__ = ["Box", "Mask", "Atributos"]
