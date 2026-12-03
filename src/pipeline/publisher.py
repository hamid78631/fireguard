"""Publication des alertes sur MQTT (contrat 8.3 du README)."""

import paho.mqtt.client as mqtt

from src.common.schemas import Evenement


class Publieur:
    """Publie les evenements sur le broker Mosquitto."""

    def __init__(self, hote: str, port: int, topic: str):
        self.hote = hote
        self.port = port
        self.topic = topic
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.connecte = False

    def connecter(self) -> bool:
        """Tente de se connecter. Ne leve pas d'erreur si le broker est absent."""
        try:
            self.client.connect(self.hote, self.port, keepalive=60)
            self.client.loop_start()
            self.connecte = True
        except OSError as erreur:
            print(f"[mqtt] broker injoignable ({self.hote}:{self.port}) : {erreur}")
            self.connecte = False
        return self.connecte

    def publier(self, evenement: Evenement) -> bool:
        """Publie le JSON en QoS 1. Renvoie True si le broker a confirme."""
        if not self.connecte and not self.connecter():
            print("[mqtt] alerte NON publiee (elle reste dans SQLite)")
            return False

        info = self.client.publish(
            self.topic, evenement.vers_json().encode("utf-8"), qos=1
        )
        try:
            info.wait_for_publish(timeout=5)
        except (RuntimeError, ValueError) as erreur:
            print(f"[mqtt] echec de publication : {erreur}")
            return False
        return info.is_published()

    def deconnecter(self):
        """Ferme proprement la connexion."""
        if self.connecte:
            self.client.loop_stop()
            self.client.disconnect()
            self.connecte = False


if __name__ == "__main__":
    # Test : publie un evenement d'exemple
    from src.common.config import charger_config
    from src.common.schemas import creer_evenement

    config = charger_config()
    publieur = Publieur(config.mqtt_hote, config.mqtt_port, config.mqtt_topic)
    evenement = creer_evenement("cam01", ["fire"], 0.87, 8, 10)

    if publieur.connecter():
        print("Publie :", publieur.publier(evenement))
    else:
        print("Pas de broker : normal si Mosquitto (P3) n'est pas lance.")
    publieur.deconnecter()