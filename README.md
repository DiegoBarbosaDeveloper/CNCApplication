# Detector de puntos y regresión

Aplicación de escritorio en Python con GTK4 y libadwaita para:

- Cargar una imagen de una hoja con puntos.
- Detectar automáticamente los puntos.
- Convertir sus posiciones a coordenadas con origen en la esquina inferior izquierda.
- Ajustar regresión lineal, logarítmica, `ln` y polinómica.

## Requisitos

- Python 3.12 o superior.
- GTK4 y libadwaita disponibles en el sistema.
- Pillow instalado en el entorno de Python.

## Instalación

```bash
python3 -m pip install pillow
```

En Linux, si faltan las bibliotecas GTK, instala los paquetes del sistema correspondientes a GTK4 y libadwaita.

## Ejecución

```bash
python3 app.py
```

## Notas

- La detección automática funciona mejor con puntos oscuros sobre fondo claro.
- Las coordenadas mostradas son en píxeles.
- La regresión logarítmica requiere `x > 0` y la regresión `ln` requiere `y > 0`.# Detector de puntos y regresión

Aplicación de escritorio en Python para:

- Cargar una imagen de una hoja con puntos.
- Detectar automáticamente los puntos en la imagen.
- Convertir sus posiciones a coordenadas con origen en la esquina inferior izquierda.
- Ajustar regresión lineal, logarítmica, `ln` y polinómica.
- Generar un SVG con los puntos detectados.
- Exportar la regresión como una línea simple en SVG de 6 cm x 7 cm.
- Convertir ese SVG a G-code con la librería `svg2gcode` y enviarlo por puerto serial a un Arduino.

## Requisitos

- Python 3.12 o superior.

## Instalación

```bash
python3 -m pip install -r requirements.txt
```

## Ejecución

```bash
python3 app.py
```

## Notas

- La detección automática funciona mejor con puntos oscuros sobre fondo claro.
- Las coordenadas mostradas son en píxeles.
- La regresión logarítmica requiere `x > 0` y la regresión `ln` requiere `y > 0`.
- El flujo SVG y G-code se controla desde los botones `Exportar SVG` y `SVG a G-code y enviar`.
- El SVG se guarda con unidades en centímetros; el G-code equivalente se genera en milímetros porque el CNC trabaja en mm.
- Si tu Arduino está en otro puerto, cambia el valor por defecto `/dev/ttyUSB0` en la interfaz.# CNCApplication
