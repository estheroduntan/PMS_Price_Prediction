document.addEventListener("DOMContentLoaded", function () {
  // Set current date in header
  const now = new Date();
  const options = {
    weekday: "long",
    year: "numeric",
    month: "long",
    day: "numeric",
  };
  document.querySelector(".date").textContent = now.toLocaleDateString(
    "en-US",
    options
  );

  // Add animation to cards on load
  const cards = document.querySelectorAll(".card");
  cards.forEach((card, index) => {
    card.style.opacity = "0";
    card.style.transform = "translateY(20px)";
    card.style.transition = "all 0.5s ease";

    setTimeout(() => {
      card.style.opacity = "1";
      card.style.transform = "translateY(0)";
    }, index * 200);
  });

  // Simulate export button functionality
  const exportBtn = document.querySelector(".btn-export");
  if (exportBtn) {
    exportBtn.addEventListener("click", function () {
      alert(
        "Export functionality would be implemented here!\nThis could export to CSV, PDF, or other formats."
      );
    });
  }
});
