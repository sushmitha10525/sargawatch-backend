import bcrypt from "bcryptjs";

const run = async () => {
  const adminPass = "Adm!n#Bloom2026@Secure";
  const officerPass = "0ff!cer@Watch2026#Care";

  const adminHash = await bcrypt.hash(adminPass, 10);
  const officerHash = await bcrypt.hash(officerPass, 10);

  console.log("Admin Hash:", adminHash);
  console.log("Officer Hash:", officerHash);
};

run();
