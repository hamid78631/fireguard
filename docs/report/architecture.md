## Architecture

Le système traite les images d’une caméra ou d’un fichier vidéo avec OpenCV et le modèle YOLO. Le filtre temporel confirme les détections persistantes avant de déclencher un événement.

Après confirmation, le pipeline sauvegarde les preuves (image annotée et clip), écrit l’événement dans SQLite (`evidence/events.db`) et publie son JSON sur le topic MQTT `fireguard/alerts`, via Mosquitto.

L’API FastAPI, exposée sur le port 8000, permet de consulter les événements et leurs preuves, puis de marquer un événement comme notifié. n8n, lancé sur le port 5678 par Docker Compose, héberge le workflow d’alerte prévu par P4. Le workflow consomme les messages MQTT et transmet les notifications aux contacts configurés.

Docker Compose lance Mosquitto, l’API et n8n. Les services communiquent sur le réseau Compose ; les preuves et la base SQLite restent dans `evidence/`, montée dans le conteneur API.