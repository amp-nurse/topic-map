#!/bin/sh
# Starts the Literature Topic Map inside a codespace.
if curl -s -o /dev/null http://localhost:8080; then
  echo "The app is already running. Open it from the PORTS tab (globe icon next to port 8080)."
  exit 0
fi
echo ""
echo "Starting the Literature Topic Map..."
echo "It opens in a new browser tab in about 30 seconds."
echo "If no tab opens, go to the PORTS tab below and click the globe icon next to port 8080."
echo "Keep this window open while you use the app."
echo ""
exec R --quiet --no-echo -e "shiny::runApp('/app', host = '0.0.0.0', port = 8080, launch.browser = FALSE)"
