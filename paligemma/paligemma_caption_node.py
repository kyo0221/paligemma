import traceback

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_system_default
from std_msgs.msg import String

from paligemma.inference import PaliGemmaInference
from paligemma.zed_api_utils import ZedApiUtils


class PaliGemmaCaptionNode(Node):
    def __init__(self):
        super().__init__("paligemma_caption_node")

        self.declare_parameter("interval_ms", 500)
        self.declare_parameter("prompt", "caption en")
        self.declare_parameter("max_new_tokens", 64)

        self.interval_ms = int(self.get_parameter("interval_ms").value)
        self.prompt = str(self.get_parameter("prompt").value)
        self.max_new_tokens = int(self.get_parameter("max_new_tokens").value)
        if self.interval_ms <= 0:
            raise ValueError("interval_ms must be a positive integer")

        self.text_pub = self.create_publisher(
            String,
            "/text",
            qos_profile_system_default,
        )

        self.zed = ZedApiUtils()
        self.inference = PaliGemmaInference(
            prompt=self.prompt,
            max_new_tokens=self.max_new_tokens,
        )
        self.is_inferencing = False

        self.create_timer(self.interval_ms / 1000.0, self.timer_callback)
        self.get_logger().info(
            "paligemma_caption_node started: "
            f"interval_ms={self.interval_ms}, prompt={self.prompt}, "
            f"max_new_tokens={self.max_new_tokens}, topic=/text"
        )

    def timer_callback(self):
        if self.is_inferencing:
            return

        self.is_inferencing = True
        try:
            if not self.zed.grab():
                self.get_logger().warning("failed to grab image from ZED camera")
                return

            image = self.zed.get_image()
            text = self.inference.generate_text(image)

            msg = String()
            msg.data = text
            self.text_pub.publish(msg)
        except Exception as exc:
            self.get_logger().error(f"inference failed: {exc}")
            self.get_logger().debug(traceback.format_exc())
        finally:
            self.is_inferencing = False


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PaliGemmaCaptionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
