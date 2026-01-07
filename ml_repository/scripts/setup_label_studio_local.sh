#!/bin/bash
# Script pour installer Label Studio localement (développement)

echo "=========================================="
echo "Installation Label Studio (Local)"
echo "=========================================="

# Vérifier si Docker est installé
if command -v docker &> /dev/null; then
    echo "[1] Docker détecté - Installation avec Docker..."
    
    # Créer docker-compose.yml
    cat > docker-compose.yml << 'EOF'
version: '3.8'
services:
  labelstudio:
    image: heartexlabs/label-studio:latest
    ports:
      - "8080:8080"
    environment:
      - LABEL_STUDIO_HOST=0.0.0.0
      - LABEL_STUDIO_PORT=8080
    volumes:
      - ./label-studio-data:/label-studio/data
EOF
    
    echo "[2] Démarrage de Label Studio..."
    docker-compose up -d
    
    echo ""
    echo "=========================================="
    echo "Label Studio démarré!"
    echo "=========================================="
    echo "URL: http://localhost:8080"
    echo ""
    echo "Prochaines étapes:"
    echo "1. Ouvrir http://localhost:8080 dans votre navigateur"
    echo "2. Créer un compte admin"
    echo "3. Générer un Access Token (Account & Settings)"
    echo "4. Configurer:"
    echo "   export LABEL_STUDIO_URL='http://localhost:8080'"
    echo "   export LABEL_STUDIO_API_KEY='votre-token'"
    echo ""
    
else
    echo "[1] Docker non détecté - Installation avec pip..."
    
    pip install label-studio
    
    echo ""
    echo "=========================================="
    echo "Label Studio installé!"
    echo "=========================================="
    echo "Pour démarrer:"
    echo "  label-studio"
    echo ""
    echo "Puis ouvrir: http://localhost:8080"
    echo ""
fi

