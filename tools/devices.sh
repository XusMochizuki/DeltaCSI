# Source this file in a shell with the ESP-IDF environment active.
dev_path() { echo "/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_$1-if00"; }
idf() { idf.py "$@"; }
