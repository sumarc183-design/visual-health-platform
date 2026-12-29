"""Arrêt d'un calcul demandé par l'utilisateur (bouton « Ignorer cette analyse » de la démo).

Module sans dépendance : la démo l'importe au démarrage, y compris installée avec Pillow seul
(contrôle du paquet en CI), avant que numpy et torch ne soient chargés."""


class AnalysisCancelled(RuntimeError):
    """Calcul arrêté à la demande de l'utilisateur."""
