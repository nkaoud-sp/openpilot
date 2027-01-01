"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.sunnypilot.onroad.gps_info import format_gps


class TestGpsInfo(OpenpilotTestCase):
  def test_ublox(self):
    gps = log.GpsLocationData.new_message(latitude=37.7749012, longitude=-122.4194155, altitude=100., speed=20., bearingDeg=359.7,
                                          bearingAccuracyDeg=1., horizontalAccuracy=1.4, satelliteCount=14)
    self.assertEqual(format_gps(gps, True), ["Lat 37.77490", "Lon -122.41942", "72 km/h  N 0°", "Alt 100 m", "Acc 1.4 m  14 sats"])
    self.assertEqual(format_gps(gps, False), ["Lat 37.77490", "Lon -122.41942", "45 mph  N 0°", "Alt 328 ft", "Acc 5 ft  14 sats"])

  def test_qcom_missing_fields(self):
    # no horizontal accuracy or satellite count, and no usable heading
    gps = log.GpsLocationData.new_message(latitude=1., longitude=2., altitude=3., bearingAccuracyDeg=180.)
    self.assertEqual(format_gps(gps, True), ["Lat 1.00000", "Lon 2.00000", "0 km/h", "Alt 3 m"])
