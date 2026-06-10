# 🥊 MANO A MANO — Rock Paper Scissors AI Battle

Juego épico de Piedra-Papel-Tijera usando tu modelo YOLO entrenado.

## Instalación rápida

```bash
pip install ultralytics opencv-python torch
```

## Jugar

```bash
python game.py
```

## Controles

| Tecla       | Acción               |
|-------------|----------------------|
| `ESPACIO`   | Iniciar ronda        |
| `R`         | Reiniciar partida    |
| `Q` / `Esc` | Salir                |

## Cómo jugar

1. Abre el juego. Verás tu cámara a la izquierda.
2. Pon tu mano frente a la cámara.
3. El modelo detectará **✊ Piedra**, **📄 Papel** o **✂️ Tijera** en tiempo real.
4. Presiona **ESPACIO** para iniciar una ronda (cuenta regresiva de 3 segundos).
5. Al llegar a 0, se captura tu gesto y la IA elige su movida.
6. ¡Primer jugador en ganar la mayoría de 5 rondas gana!

## Estructura del proyecto

```
rps_game/
├── game.py          ← Juego principal
├── best.pt          ← Tu modelo YOLO entrenado
├── requirements.txt
└── README.md
```

## Clases del modelo

| ID | Clase   | Símbolo |
|----|---------|---------|
| 0  | papel   | 📄      |
| 1  | piedra  | ✊      |
| 2  | tijera  | ✂️      |

## Modo Demo

Si `ultralytics` o `torch` no están instalados, el juego corre en **modo demo**
con detecciones aleatorias para que puedas probar la interfaz sin el modelo.

## Tips para mejor detección

- Buena iluminación
- Fondo simple y contrastante
- Mano a ~40-80 cm de la cámara
- Gestos claros y sostenidos por ~1 segundo
