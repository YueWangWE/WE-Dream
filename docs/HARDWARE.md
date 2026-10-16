# G1 hardware and robot services

<span style="color:red">🔴 TODO — deployment team: complete and verify this guide with the final hardware revisions, installation steps, service commands, calibration and startup/shutdown sequence.</span>

Policy-server/client commands and model settings are in [Deployment](DEPLOYMENT.md). Install the [deployment environment](ENVIRONMENT.md#rtx-5090--blackwell-deployment) and choose a [G1 policy checkpoint](CHECKPOINTS.md#g1-finetuned-models) first.

## Hardware configuration

The paper describes the following setup. The deployment team should fill in the installation details for the released system.

| Component | Paper setup | Details to add |
|---|---|---|
| Robot | Unitree G1 | Hardware revision and firmware |
| Hands | Two 7-DOF Dex3-1 hands | Connections and calibration |
| Neck | Two-DOF TWIST2 neck | Mounting, motor configuration and zero positions |
| Camera | Neck-mounted ZED Mini stereo camera | Mounting, camera settings and calibration |
| Policy inference | One RTX 5090 | Host configuration and robot network topology |

## Robot services

<span style="color:red">🔴 TODO — add exact dependency versions, installation and launch commands for the camera, measured-state, SONIC/WBC, encoder and neck services.</span>

The current client code expects:

- An external SONIC stack with `gear_sonic.utils.teleop.zmq.zmq_planner_sender` and `encoder_client`. Set `SONIC_ROOT=external/sonic`; `SONIC_ENCODER_MODEL` overrides the relative encoder asset path.
- A neck-mounted ZED camera service, returning a four-part ZMQ response; the client consumes the first RGB image. The camera program is not bundled.
- WBC measured-state service (body qpos and hands) and a SONIC/WBC action consumer using Protocol v4.
- Measured neck `[yaw,pitch]` on port 5560 and a separate neck command subscriber on port 5570. Do not run another publisher bound to the same command port.

These describe the implemented interfaces. Complete the service installation and bring-up commands before using this guide for a physical robot.

## Integration details to complete

- [ ] Document service hosts, ports, topics and message layouts, with a minimal connectivity check.
- [ ] Specify body/hand/neck units, signs, calibration and control timing.
- [ ] Document service startup order, healthy-status checks and shutdown procedure.
- [ ] Verify camera preprocessing: data conversion pads 672×376 images to 672×384; the RTC neck client resizes to 672×384; the ordinary client forwards the original image. This difference is recorded for the deployment team to resolve.

The remaining cross-team checks are tracked in [Release review](RELEASE_REVIEW.md#deployment-team-checks).
