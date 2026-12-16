.PHONY: help build up down logs ps exec clean rebuild health scale-workers

help:
	@echo "🎙️  Whisper Fine-Tuning: Docker Compose Commands"
	@echo ""
	@echo "Setup & Lifecycle:"
	@echo "  make build              - Build all Docker images"
	@echo "  make up                 - Start all services (foreground)"
	@echo "  make up-detached        - Start all services (background)"
	@echo "  make down               - Stop all services"
	@echo "  make clean              - Remove containers & volumes (⚠️  deletes data)"
	@echo "  make rebuild            - Rebuild images & restart services"
	@echo ""
	@echo "Monitoring & Debugging:"
	@echo "  make ps                 - Show service status"
	@echo "  make logs               - Stream all logs"
	@echo "  make logs-api           - Stream FastAPI logs"
	@echo "  make logs-ui            - Stream Streamlit logs"
	@echo "  make logs-worker        - Stream training worker logs"
	@echo "  make health             - Check service health"
	@echo ""
	@echo "Service Access:"
	@echo "  make exec-api           - Enter FastAPI container shell"
	@echo "  make exec-ui            - Enter Streamlit container shell"
	@echo "  make exec-worker        - Enter training worker shell"
	@echo "  make redis-cli          - Open Redis CLI"
	@echo ""
	@echo "Scaling & Configuration:"
	@echo "  make scale-workers NUM=3   - Scale to N training workers"
	@echo "  make test-api           - Test API health"
	@echo "  make submit-job          - Submit sample training job"
	@echo ""
	@echo "Services:"
	@echo "  Streamlit    → http://localhost:8501"
	@echo "  FastAPI      → http://localhost:8000/docs"
	@echo "  MLflow       → http://localhost:5000"

# ==================== Build ====================
build:
	@echo "🔨 Building all Docker images..."
	docker compose build

rebuild:
	@echo "🔄 Rebuilding images & restarting services..."
	docker compose down
	docker compose build --pull
	docker compose up -d
	@echo "✅ Services restarted. Check status with 'make ps'"

# ==================== Lifecycle ====================
up:
	@echo "▶️  Starting all services (foreground)..."
	docker compose up

up-detached:
	@echo "▶️  Starting all services (background)..."
	docker compose up -d
	@echo "✅ Services started. View status: make ps"

down:
	@echo "⏹️  Stopping all services..."
	docker compose down
	@echo "✅ Services stopped. Volumes preserved."

clean:
	@echo "🗑️  Removing containers & volumes..."
	docker compose down -v
	@echo "✅ All containers and volumes removed."

# ==================== Monitoring ====================
ps:
	@docker compose ps

logs:
	docker compose logs -f --tail 50

logs-api:
	docker compose logs -f fastapi

logs-ui:
	docker compose logs -f streamlit

logs-worker:
	docker compose logs -f training-worker

health:
	@echo "🏥 Checking service health..."
	@echo ""
	@echo "Redis:"
	@docker compose exec redis redis-cli ping 2>/dev/null && echo "✅ Redis: OK" || echo "❌ Redis: FAILED"
	@echo ""
	@echo "API:"
	@curl -s http://localhost:8000/docs > /dev/null && echo "✅ FastAPI: OK" || echo "❌ FastAPI: FAILED"
	@echo ""
	@echo "Streamlit:"
	@curl -s http://localhost:8501 > /dev/null && echo "✅ Streamlit: OK" || echo "❌ Streamlit: FAILED"
	@echo ""
	@echo "MLflow:"
	@curl -s http://localhost:5000 > /dev/null && echo "✅ MLflow: OK" || echo "❌ MLflow: FAILED"

# ==================== Access ====================
exec-api:
	docker compose exec fastapi bash

exec-ui:
	docker compose exec streamlit bash

exec-worker:
	docker compose exec training-worker bash

redis-cli:
	docker compose exec redis redis-cli

# ==================== Testing ====================
test-api:
	@echo "📡 Testing API..."
	curl -s http://localhost:8000/docs | grep -q "FastAPI" && echo "✅ API is responding" || echo "❌ API is not responding"

submit-job:
	@echo "📤 Submitting sample training job..."
	@curl -X POST http://localhost:8000/train \
		-H "Content-Type: application/json" \
		-d '{"epochs": 1, "batch_size": 2, "learning_rate": 1e-4, "lora_rank": 8, "description": "Makefile test"}' \
		-s | jq .

# ==================== Scaling ====================
scale-workers:
	@echo "📈 Scaling training workers to $(NUM)..."
	docker compose up -d --scale training-worker=$(NUM)
	@echo "✅ Scaled to $(NUM) workers. Check with 'make ps'"

# ==================== Utility ====================
stats:
	docker stats

restart:
	@echo "🔄 Restarting all services..."
	docker compose restart
	@echo "✅ Services restarted."

pull:
	@echo "⬇️  Pulling latest base images..."
	docker compose pull

.DEFAULT_GOAL := help
