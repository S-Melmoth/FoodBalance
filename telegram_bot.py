"""Run Telegram locally without the Compose gateway."""
import asyncio
import logging

from services.telegram.handlers import main

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
